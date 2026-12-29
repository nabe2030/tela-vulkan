#include "studio_queue.h"

#include "serve.h"

#include <algorithm>
#include <exception>
#include <utility>

namespace tela::cli::studio {

using nlohmann::json;

Queue::Queue(Store& store, Hub& hub, Backend backend) : store_(store), hub_(hub), backend_(std::move(backend)) {
  worker_ = std::thread([this] { work(); });
}

Queue::~Queue() {
  request_stop();
  join();
}

const char* Queue::name_of(Status s) {
  switch (s) {
    case Status::waiting: return "waiting";
    case Status::running: return "running";
    case Status::stopping: return "stopping";
    case Status::done: return "done";
    case Status::failed: return "failed";
    case Status::cancelled: return "cancelled";
  }
  return "waiting";
}

json Queue::to_json(const Job& job) {
  return {{"id", job.id}, {"status", name_of(job.status)}, {"output", job.output}, {"error", job.error}, {"state", job.state}};
}

json Queue::add(json page_state) {
  std::lock_guard<std::mutex> lock(mu_);
  if (is_stopped_) throw BadRequest("server is shutting down", "state", 503, "service_unavailable");
  if (waiting_.size() >= k_max_waiting)
    throw BadRequest("the studio queue is full (" + std::to_string(k_max_waiting) + " waiting jobs)", "state", 429, "queue_full");
  Job job;
  job.reserved = store_.reserve_output(page_state);
  job.spec = to_spec(page_state, store_, job.reserved.path());  // bad input throws, and the empty file is removed
  job.id = "job-" + std::to_string(next_id_++);
  job.output = job.reserved.path().filename().string();
  job.state = std::move(page_state);
  const json out = {{"id", job.id}, {"output", job.output}};
  waiting_.push_back(std::move(job));
  ++version_;
  wake_.notify_one();
  return out;
}

bool Queue::remove(std::string_view id) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto is_it = [&](const Job& j) { return j.id == id; };
  if (running_ && running_->id == id) {
    running_->status = Status::stopping;
    hub_.stop_studio(backend_.cancel);
  } else if (const auto w = std::find_if(waiting_.begin(), waiting_.end(), is_it); w != waiting_.end()) {
    waiting_.erase(w);
  } else if (const auto f = std::find_if(finished_.begin(), finished_.end(), is_it); f != finished_.end()) {
    finished_.erase(f);
  } else {
    return false;
  }
  ++version_;
  return true;
}

void Queue::clear_waiting() {
  std::lock_guard<std::mutex> lock(mu_);
  waiting_.clear();
  ++version_;
}

json Queue::list() const {
  std::lock_guard<std::mutex> lock(mu_);
  json jobs = json::array();
  if (running_) jobs.push_back(to_json(*running_));
  for (const Job& j : waiting_) jobs.push_back(to_json(j));
  for (const Job& j : finished_) jobs.push_back(to_json(j));
  return {{"version", version_}, {"jobs", std::move(jobs)}};
}

std::uint64_t Queue::version() const {
  std::lock_guard<std::mutex> lock(mu_);
  return version_;
}

void Queue::request_stop() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (is_stopped_) return;
  is_stopped_ = true;
  waiting_.clear();
  if (running_) {
    running_->status = Status::stopping;
    hub_.stop_studio(backend_.cancel);
  }
  ++version_;
  wake_.notify_all();
}

void Queue::join() noexcept {
  if (worker_.joinable()) worker_.join();
}

std::optional<std::string> Queue::render(Job& job) {
  try {
    backend_.render(job.spec, [this](int) { hub_.repeat_stop(backend_.cancel); });  // the engine clears an early cancel
    store_.write_sidecar(job.reserved.path(), job.state);
    job.reserved.commit();
    return std::nullopt;
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "render failed";
  }
}

void Queue::retire(Job job) {
  job.spec = {};
  job.reserved = {};  // an uncommitted reservation removes its empty file
  finished_.push_front(std::move(job));
  if (finished_.size() > k_max_finished) finished_.pop_back();
}

void Queue::work() {
  std::unique_lock<std::mutex> lock(mu_);
  while (true) {
    wake_.wait(lock, [&] { return is_stopped_ || !waiting_.empty(); });
    if (is_stopped_) return;
    running_ = std::move(waiting_.front());
    waiting_.pop_front();
    running_->status = Status::running;
    ++version_;
    hub_.begin(running_->output);
    Job& job = *running_;  // only this thread replaces running_; others change its status alone, under mu_

    lock.unlock();
    std::optional<std::string> error = render(job);
    lock.lock();

    const bool is_cancelled = error && job.status == Status::stopping;
    const std::string out = job.reserved.path().string();
    job.status = !error ? Status::done : is_cancelled ? Status::cancelled : Status::failed;
    if (error && !is_cancelled) job.error = *error;
    retire(std::move(job));
    running_.reset();
    ++version_;
    if (!error) hub_.finish(out);
    else if (is_cancelled) hub_.cancelled();
    else hub_.fail(std::move(*error));
  }
}

}
