//===- Module.cpp - The native part of the module -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Array.h"

using namespace yothon;

static int fill(PyObject *Module) {
  Error = PyErr_NewException("yothon.Error", PyExc_RuntimeError, nullptr);
  check(PyModule_AddObjectRef(Module, "Error", Error));
  addTypes(Module);
  addArray(Module);
  addDevice(Module);
  addKernel(Module);
  addSort(Module);
  return 0;
}

PyMODINIT_FUNC PyInit__core() {
  static PyModuleDef_Slot Slots[] = {{Py_mod_exec, slot<fill>()}, {0, nullptr}};
  static PyModuleDef Definition = {PyModuleDef_HEAD_INIT,
                                   "yothon._core",
                                   nullptr,
                                   0,
                                   nullptr,
                                   Slots,
                                   nullptr,
                                   nullptr,
                                   nullptr};
  return PyModuleDef_Init(&Definition);
}
