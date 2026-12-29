// tela-rocm: the studio render queue and the turns it shares with agent renders.
#include "common/test_support.h"
#include "core/os.h"
#include "render_spec.h"
#include "studio_hub.h"
#include "studio_queue.h"
#include "studio_store.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;
using cli::studio::Hub;
using cli::studio::Queue;
using cli::studio::Store;
using cli::studio::Turn;
using nlohmann::json;

namespace {

struct TempDir {
  fs::path dir;
  TempDir() : dir(fs::temp_directory_path() / ("tela_studio_queue_" + std::to_string(os::process_id()) + "_" +
                                               std::to_string(cli::random_seed()))) {
    fs::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void eventually(const std::function<bool()>& ok, const std::string& what) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!ok()) {
    require(std::chrono::steady_clock::now() < deadline, "timed out: " + what);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

class Engine {  // a stand-in for tela_render: runs until it is let go or cancelled, and clears old cancels when it begins
 public:
  std::mutex render_mu;
  std::atomic<bool> cancelled{false};
  std::atomic<int> cancels{0};

  void cancel() { ++cancels; cancelled = true; }
  void let_go(int renders = 1) {
    std::lock_guard<std::mutex> lock(mu_);
    passes_ += renders;
    cv_.notify_all();
  }
  std::vector<std::string> started() const {
    std::lock_guard<std::mutex> lock(mu_);
    return started_;
  }
  void run(const std::string& name, const std::function<void(int)>& on_progress = {}) {
    cancelled = false;
    std::unique_lock<std::mutex> lock(mu_);
    started_.push_back(name);
    while (passes_ == 0) {
      lock.unlock();
      if (on_progress) on_progress(1);
      if (cancelled) throw std::runtime_error("cancelled");
      lock.lock();
      cv_.wait_for(lock, std::chrono::milliseconds(2));
    }
    --passes_;
  }

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  int passes_ = 0;
  std::vector<std::string> started_;
};

json page(const std::string& prompt) { return {{"prompt", prompt}, {"frames", 1}, {"seed", 7}, {"size", "64x64"}}; }

struct Rig {
  TempDir tmp;
  Engine engine;
  Hub hub;
  Store store;
  std::atomic<bool> is_failing{false};
  std::function<void()> before_engine;  // runs with the lock held, before the engine begins: a weight reload
  Queue queue{store, hub, {.render = [this](const cli::RenderSpec& spec, const std::function<void(int)>& on_progress) {
                             const Turn turn(engine.render_mu, &hub, true);
                             if (before_engine) before_engine();
                             engine.run(spec.prompt, on_progress);
                             if (is_failing.exchange(false)) throw std::runtime_error("out of memory");
                             std::ofstream(spec.out, std::ios::binary) << "R";
                           },
                           .cancel = [this] { engine.cancel(); }}};

  std::string add(const std::string& prompt) { return queue.add(page(prompt))["id"].get<std::string>(); }
  std::string status(const std::string& id) const {
    const json list = queue.list();
    for (const json& j : list["jobs"])
      if (j["id"] == id) return j["status"].get<std::string>();
    return "";
  }
  void await(const std::string& id, const std::string& want) const {
    eventually([&] { return status(id) == want; }, id + " to be " + want + ", is '" + status(id) + "'");
  }
  void await_started(std::size_t n) const {
    eventually([&] { return engine.started().size() == n; }, std::to_string(n) + " renders to start");
  }
  explicit Rig(const fs::path& out = {}) : store(out.empty() ? tmp.dir / "out" : out) {}

  std::size_t files() const {
    std::size_t n = 0;
    for (const auto& e : fs::directory_iterator(store.dir())) n += e.is_regular_file() ? 1 : 0;
    return n;
  }
};

void test_order_and_history() {
  Rig r;
  const std::string a = r.add("a"), b = r.add("b"), c = r.add("c");
  r.await_started(1);
  const json jobs = r.queue.list()["jobs"];
  require(jobs.size() == 3 && jobs[0]["id"] == a && jobs[1]["id"] == b && jobs[2]["id"] == c, "running first, then in order");
  require(jobs[0]["status"] == "running" && jobs[1]["status"] == "waiting", "statuses: " + jobs.dump());
  require(jobs[1]["state"]["prompt"] == "b" && !jobs[1]["output"].get<std::string>().empty(), "a job carries its state and output");
  const std::uint64_t before = r.queue.version();
  r.engine.let_go(3);
  r.await(c, "done");
  for (int i = 0; i < 50; ++i) {
    const std::string next = r.add("next");
    require(r.hub.state(0, 0, 0)["phase"] != "done" && r.status(next) == "running", "add() never leaves the last render's done on show");
    r.engine.let_go();
    r.await(next, "done");
  }
  require(r.store.history()[0]["seconds"] > 0.0, "the render time is kept");
  require(r.queue.version() > before, "the version moves with the list");
  const std::vector<std::string> started = r.engine.started();
  require(std::vector<std::string>(started.begin(), started.begin() + 3) == std::vector<std::string>({"a", "b", "c"}), "jobs run in the order they were added");
  require(r.store.history().size() == 53, "each finished job is in the history");
  const json ended = r.queue.list()["jobs"];
  require(ended.size() == cli::studio::k_max_finished && ended[0]["state"]["prompt"] == "next", "the newest are listed, newest first");
}

void test_failure_starts_the_next() {
  Rig r;
  r.is_failing = true;
  const std::string a = r.add("a"), b = r.add("b");
  r.engine.let_go(2);
  r.await(b, "done");
  require(r.status(a) == "failed", "the failed job stays listed");
  const json list = r.queue.list();
  for (const json& j : list["jobs"])
    if (j["id"] == a) require(j["error"] == "out of memory" && j["state"]["prompt"] == "a", "with its error and settings");
  require(r.files() == 2, "a failed job leaves no empty output");
  const json past = r.store.history();
  require(past.size() == 2, "both are in the history");
  for (const json& e : past)
    if (e["status"] == "failed") require(e["error"] == "out of memory" && e["state"]["prompt"] == "a" && e["name"] == a, "the failure too");
}

void test_cancel_waiting_and_clear() {
  Rig r;
  const std::string a = r.add("a"), b = r.add("b"), c = r.add("c"), d = r.add("d");
  r.await_started(1);
  require(r.queue.remove(b) && r.status(b).empty(), "a waiting job is dropped");
  require(!r.queue.remove(b) && !r.queue.remove("job-999"), "an unknown job is reported");
  require(r.engine.cancels == 0 && r.status(a) == "running", "the running job is left alone");
  r.queue.clear_waiting();
  require(r.status(c).empty() && r.status(d).empty() && r.status(a) == "running", "clear drops only waiting jobs");
  require(r.files() == 1, "dropped jobs leave no empty output");
  r.engine.let_go();
  r.await(a, "done");
  require(r.engine.started().size() == 1, "dropped jobs never start");
}

void test_stop_running() {
  Rig r;
  const std::string a = r.add("a"), b = r.add("b");
  r.await_started(1);
  require(r.queue.remove(a), "stop the running job");
  r.await(a, "cancelled");
  r.await_started(2);
  require(r.status(b) == "running", "the next job starts and is not hit by the same stop");
  r.engine.let_go();
  r.await(b, "done");
  const json past = r.store.history();
  require(past.size() == 2 && past[1]["status"] == "cancelled" && past[1]["state"]["prompt"] == "a", "a stopped job is kept: " + past.dump());
}

void test_stop_before_the_engine_begins() {  // tela_render clears the cancel flag when it begins
  Rig r;
  std::atomic<bool> is_loading{false}, is_loaded{false};
  r.before_engine = [&] {
    is_loading = true;
    eventually([&] { return is_loaded.load(); }, "the reload to end");
  };
  const std::string a = r.add("a");
  eventually([&] { return is_loading.load(); }, "the reload to begin");
  require(r.queue.remove(a), "stop during the reload");
  is_loaded = true;
  r.await(a, "cancelled");
}

void test_stop_behind_an_agent() {
  Rig r;
  std::optional<Turn> agent(std::in_place, r.engine.render_mu, &r.hub, false);
  const std::string a = r.add("a"), b = r.add("b");
  eventually([&] { return r.hub.state(0, 0, 0)["phase"] == "waiting"; }, "the studio job to wait for the agent");
  require(r.queue.remove(a), "stop the job that waits for the agent");
  r.await(a, "cancelled");
  require(r.engine.cancels == 0, "the agent's render is not cancelled");
  require(r.engine.started().empty(), "the stopped job never reaches the engine");
  agent.reset();
  r.engine.let_go();
  r.await(b, "done");
}

void test_agent_cancel_spares_the_studio() {
  Rig r;
  const std::string a = r.add("a");
  r.await_started(1);
  r.hub.cancel_agent([&] { r.engine.cancel(); });
  require(r.engine.cancels == 0, "an agent job cancelled while it waits does not stop the studio's render");
  r.engine.let_go();
  r.await(a, "done");
  const Turn agent(r.engine.render_mu, &r.hub, false);
  r.hub.cancel_agent([&] { r.engine.cancel(); });
  require(r.engine.cancels == 1, "an agent's own render is cancelled");
}

void test_turns_alternate() {
  Rig r;
  const std::string a = r.add("s1");
  r.add("s2");
  const std::string last = r.add("s3");
  r.await_started(1);
  std::atomic<int> asked{0};
  std::thread agent([&] {
    for (int i = 1; i <= 3; ++i) {
      ++asked;
      const Turn turn(r.engine.render_mu, &r.hub, false);
      r.engine.run("a" + std::to_string(i));
    }
  });
  eventually([&] { return asked == 1; }, "the agent to ask");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let it take its ticket
  for (std::size_t n = 2; n <= 6; ++n) {
    r.engine.let_go();
    r.await_started(n);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let the side that just finished ask again
  }
  r.engine.let_go();
  agent.join();
  r.await(last, "done");
  require(r.engine.started() == std::vector<std::string>({"s1", "a1", "s2", "a2", "s3", "a3"}), "both sides take turns");
}

void test_move() {
  Rig r;
  r.add("a");
  const std::string b = r.add("b"), c = r.add("c"), d = r.add("d");
  r.await_started(1);
  require(r.queue.move(d, -1) && r.queue.move(b, 1), "move two waiting jobs");  // b c d -> b d c -> d b c
  require(r.queue.move(d, -1) && r.queue.move(c, 1), "the ends stay put");
  require(!r.queue.move("job-1", 1), "an unknown job is reported");
  r.engine.let_go(4);
  r.await(c, "done");
  require(r.engine.started() == std::vector<std::string>({"a", "d", "b", "c"}), "jobs run in the new order");
}

void test_restart() {
  const TempDir tmp;
  const fs::path out = tmp.dir / "out";
  {
    Rig r(out);
    r.add("a");
    r.add("b");
    const std::string c = r.add("c");
    r.await_started(1);
    require(r.queue.move(c, -1), "c before b");
  }  // closing the studio stops a
  {
    json saved = Store(out).load_queue();
    require(saved.size() == 3, "the interrupted job is saved with the waiting ones: " + saved.dump());
    json gone = page("gone");
    gone["refs"] = {{{"id", "deadbeefdeadbeef"}, {"kind", "picture"}}};
    saved.push_back({{"id", "job-9"}, {"output", ""}, {"state", gone}});
    Store(out).save_queue(saved);
  }
  Rig r(out);
  require(r.files() == 3, "each restored job reserves one output");
  json list = r.queue.list();
  require(list["paused"] == true && list["jobs"].size() == 4, "the jobs are back: " + list.dump());
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  require(r.engine.started().empty(), "a restart does not start the GPU");
  const json past = r.store.history();
  require(past.size() == 1 && past[0]["status"] == "failed", "a job whose reference is gone is kept as failed: " + past.dump());
  r.engine.let_go(3);
  r.queue.resume();
  eventually([&] { return r.engine.started().size() == 3; }, "the restored jobs to run");
  require(r.engine.started() == std::vector<std::string>({"a", "c", "b"}), "in their saved order");
  eventually([&] { return r.store.history().size() == 4; }, "all to finish");
  require(r.queue.list()["paused"] == false && Store(out).load_queue().empty(), "nothing is left to restore");
}

void test_limits_and_shutdown() {
  Rig r;
  const std::string a = r.add("a");
  r.await_started(1);
  for (std::size_t i = 0; i < cli::studio::k_max_waiting; ++i) r.add("w");
  const auto status_of = [&](const json& state) {
    try { r.queue.add(state); } catch (const cli::BadRequest& e) { return e.status; }
    return 0;
  };
  require(status_of(page("one more")) == 429, "a full queue answers 429");
  r.queue.clear_waiting();
  require(status_of({{"prompt", "x"}, {"refs", {{{"id", "deadbeefdeadbeef"}, {"kind", "picture"}}}}}) == 400, "a bad job is refused at once");
  require(r.files() == 1, "refused jobs leave no empty output");
  r.add("never");
  r.queue.request_stop();
  r.queue.join();
  require(r.status(a) == "waiting" && r.engine.started().size() == 1, "a shutdown stops the running job and starts no other");
  require(status_of(page("late")) == 503, "no jobs after a shutdown");
}

}

int main() {
  return check::run("studio_queue", [] {
    test_order_and_history();
    test_failure_starts_the_next();
    test_cancel_waiting_and_clear();
    test_stop_running();
    test_stop_before_the_engine_begins();
    test_stop_behind_an_agent();
    test_agent_cancel_spares_the_studio();
    test_turns_alternate();
    test_move();
    test_restart();
    test_limits_and_shutdown();
  });
}
