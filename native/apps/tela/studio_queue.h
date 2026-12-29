#pragma once

#include "output_name.h"
#include "render_spec.h"
#include "studio_hub.h"
#include "studio_store.h"

#include <nlohmann/json.hpp>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace tela::cli::studio {

inline constexpr std::size_t k_max_waiting = 100;   // each waiting job holds its page state and an output name
inline constexpr std::size_t k_max_finished = 50;  // per server session; the history on disk keeps every finished render

class Queue {  // tela-rocm: runs studio renders one at a time, in the order they were added, on its own thread
 public:
  struct Backend {
    std::function<void(const RenderSpec&, const std::function<void(int)>& on_progress)> render;
    std::function<void()> cancel;  // stops whatever the engine is rendering
  };

  Queue(Store& store, Hub& hub, Backend backend);
  ~Queue();
  Queue(const Queue&) = delete;
  Queue& operator=(const Queue&) = delete;

  nlohmann::json add(nlohmann::json page_state);  // {id, output}; BadRequest on a bad state, a full queue or a shutdown
  bool remove(std::string_view id);  // drops a waiting job, stops the running one, or forgets a finished one
  void clear_waiting();
  nlohmann::json list() const;  // {version, jobs: [{id, status, output, error, state}]}: running, waiting, then finished
  std::uint64_t version() const;  // changes with list()

  void request_stop() noexcept;  // no further job starts and the running one is cancelled
  void join() noexcept;

 private:
  enum class Status : std::uint8_t { waiting, running, stopping, done, failed, cancelled };
  struct Job {
    std::string id;
    Status status = Status::waiting;
    nlohmann::json state;
    RenderSpec spec;
    output_name::ReservedPath reserved;
    std::string output, error;  // output: the bare file name
  };

  void work();
  std::optional<std::string> render(Job& job);  // the error text, if it failed
  void retire(Job job);                         // call with mu_ held
  static const char* name_of(Status s);
  static nlohmann::json to_json(const Job& job);

  Store& store_;
  Hub& hub_;
  Backend backend_;

  mutable std::mutex mu_;  // taken before the hub's lock, never after it
  std::condition_variable wake_;
  std::deque<Job> waiting_, finished_;  // finished_: newest first
  std::optional<Job> running_;
  std::uint64_t next_id_ = 1, version_ = 1;
  bool is_stopped_ = false;
  std::thread worker_;
};

}
