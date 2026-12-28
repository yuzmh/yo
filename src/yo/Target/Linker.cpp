//===- Linker.cpp - Objects for HIP ---------------------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// LLVM writes relocatable objects, while ROCm loads shared ones. The library
// amd_comgr links them. HIP needs it too, so it is wherever HIP is.
//
//===----------------------------------------------------------------------===//

#include "yo/Target/Linker.h"
#include "yo/Runtime/HIP.h"
#include "yo/Support/Error.h"
#include <cstdint>

using namespace llvm;

namespace yo {

namespace {

/// Objects of the library are numbers.
using comgr_handle = uint64_t;

/// The version of the library that the following numbers belong to.
constexpr size_t want_major = 3;

/// The action that links relocatable objects to a shared one.
constexpr int link_action = 7;

/// Kinds of data.
enum comgr_kind : int { log = 5, relocatable = 7, executable = 8 };

/// The functions of amd_comgr, or the reason why there are none.
struct comgr {
  void (*get_version)(size_t *major, size_t *minor);
  int (*status_text)(int code, const char **text);

  int (*new_data)(int kind, comgr_handle *data);
  int (*free_data)(comgr_handle data);
  int (*set_data)(comgr_handle data, size_t size, const char *bytes);
  int (*set_name)(comgr_handle data, const char *name);
  int (*get_data)(comgr_handle data, size_t *size, char *bytes);

  int (*new_set)(comgr_handle *set);
  int (*free_set)(comgr_handle set);
  int (*add_to_set)(comgr_handle set, comgr_handle data);
  int (*get_from_set)(comgr_handle set, int kind, size_t idx, comgr_handle *data);

  int (*new_action)(comgr_handle *action);
  int (*free_action)(comgr_handle action);
  int (*set_chip)(comgr_handle action, const char *name);
  int (*set_logging)(comgr_handle action, bool on);
  int (*run)(int kind, comgr_handle action, comgr_handle input,
             comgr_handle output);

  std::string error;

  comgr();

  void find(ROCmLibrary &l);
  LogicalResult check(int code) const;
};

/// Look up all functions in \p L.
void comgr::find(ROCmLibrary &l) {
  l.find(get_version, "amd_comgr_get_version");
  l.find(status_text, "amd_comgr_status_string");

  l.find(new_data, "amd_comgr_create_data");
  l.find(free_data, "amd_comgr_release_data");
  l.find(set_data, "amd_comgr_set_data");
  l.find(set_name, "amd_comgr_set_data_name");
  l.find(get_data, "amd_comgr_get_data");

  l.find(new_set, "amd_comgr_create_data_set");
  l.find(free_set, "amd_comgr_destroy_data_set");
  l.find(add_to_set, "amd_comgr_data_set_add");
  l.find(get_from_set, "amd_comgr_action_data_get_data");

  l.find(new_action, "amd_comgr_create_action_info");
  l.find(free_action, "amd_comgr_destroy_action_info");
  l.find(set_chip, "amd_comgr_action_info_set_isa_name");
  l.find(set_logging, "amd_comgr_action_info_set_logging");
  l.find(run, "amd_comgr_do_action");
}

comgr::comgr() {
  ROCmLibrary library({"libamd_comgr.so.3"});

  if (library.Error.empty())
    find(library);

  if (!library.Error.empty()) {
    error = "cannot open amd_comgr, the linker of ROCm: " + library.Error;
    return;
  }

  size_t major = 0, minor = 0;
  get_version(&major, &minor);
  if (major != want_major)
    error = "amd_comgr has version " + std::to_string(major) + "." +
            std::to_string(minor) + ", but Yo needs version " +
            std::to_string(want_major);
}

/// Set the error and fail unless \p Code is 0.
LogicalResult comgr::check(int code) const {
  if (!code)
    return success();

  const char *text = nullptr;
  status_text(code, &text);

  return reportError("amd_comgr cannot link a kernel: %s",
                     text ? text : "unknown error");
}

/// An object of the library that is freed at the end.
struct owned_handle {
  int (*release)(comgr_handle);
  comgr_handle raw = 0;

  explicit owned_handle(int (*release)(comgr_handle)) : release(release) {}
  owned_handle(const owned_handle &) = delete;
  owned_handle &operator=(const owned_handle &) = delete;

  ~owned_handle() {
    if (raw)
      release(raw);
  }
};

/// Set \p Bytes to the first data of \p Kind in \p Set. This can fail.
LogicalResult get_first(const comgr &c, const owned_handle &set, comgr_kind kind,
                       std::vector<char> &bytes) {
  owned_handle data(c.free_data);
  size_t size = 0;

  if (failed(c.check(c.get_from_set(set.raw, kind, 0, &data.raw))) ||
      failed(c.check(c.get_data(data.raw, &size, nullptr))))
    return failure();

  bytes.resize(size);

  return c.check(c.get_data(data.raw, &size, bytes.data()));
}

/// Set the error for a link that ended with \p Code, and return failure.
LogicalResult report_link_error(const comgr &c, const owned_handle &output,
                              int code) {
  std::vector<char> log;

  if (failed(get_first(c, output, comgr_kind::log, log)) || log.empty())
    return c.check(code);

  return reportError("amd_comgr cannot link a kernel: %.*s", int(log.size()),
                     log.data());
}

} // namespace

LogicalResult link_objects(ArrayRef<std::vector<char>> objects,
                          const std::string &chip, std::vector<char> &image) {
  static const comgr c;

  if (!c.error.empty())
    return reportError("%s", c.error.c_str());

  std::string name = "amdgcn-amd-amdhsa--" + chip;
  owned_handle input(c.free_set), output(c.free_set);
  owned_handle action(c.free_action);

  if (failed(c.check(c.new_set(&input.raw))) ||
      failed(c.check(c.new_set(&output.raw))) ||
      failed(c.check(c.new_action(&action.raw))))
    return failure();

  for (size_t i = 0; i < objects.size(); ++i) {
    // The set keeps the data.
    owned_handle data(c.free_data);
    std::string file = "step" + std::to_string(i) + ".o";
    if (failed(c.check(c.new_data(relocatable, &data.raw))) ||
        failed(c.check(
            c.set_data(data.raw, objects[i].size(), objects[i].data()))) ||
        failed(c.check(c.set_name(data.raw, file.c_str()))) ||
        failed(c.check(c.add_to_set(input.raw, data.raw))))
      return failure();
  }

  if (failed(c.check(c.set_chip(action.raw, name.c_str()))) ||
      failed(c.check(c.set_logging(action.raw, true))))
    return failure();

  if (int code = c.run(link_action, action.raw, input.raw, output.raw))
    return report_link_error(c, output, code);

  return get_first(c, output, executable, image);
}

} // namespace yo
