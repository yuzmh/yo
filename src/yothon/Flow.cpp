//===- Flow.cpp - Axes, variables, loops and conditions -------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include "Trace.h"

using namespace yothon;

/// Return \p T, or throw the first mistake of the kernel.
static Ref finish(Trace &T, Tensor X, int Memory = NoMemory) {
  if (!X) {
    T.K.compile();
    failWithLastError();
  }
  return wrap(Value(X, Memory));
}

static Ref createAxis(PyObject *, PyObject *Size) {
  Trace &T = Trace::get("axis()");
  return finish(T, T.getKernel().createAxis(toSize(Size)));
}

static Ref createAxes(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  Ref Out = Ref::take(PyTuple_New(Count));
  for (Py_ssize_t I = 0; I < Count; ++I)
    PyTuple_SET_ITEM(Out.get(), I, createAxis(nullptr, Args[I]).release());
  return Out;
}

static Ref createVariable(PyObject *, PyObject *const *Args, Py_ssize_t Count,
                          PyObject *Names) {
  static constexpr const char *Known[] = {"shape", "dtype"};
  PyObject *All[] = {nullptr, nullptr};
  parseArguments("var", Known, 1, Args, Count, Names, All);
  Trace &T = Trace::get("var()");
  T.HasVariables = true;
  ElementType Ty = All[1] ? toType(All[1]) : yo::F32;
  return finish(T, T.getKernel().createVariable(Ty, toShape(All[0])),
                VariableMemory);
}

//===----------------------------------------------------------------------===//
// Loops
//===----------------------------------------------------------------------===//

namespace {

/// The object of a for statement, whose body runs once in Python.
struct LoopData {
  int64_t Count = INT64_MAX;
  Ref Condition;
  enum { New, Open, Done } State = New;
};
using Loop = Box<LoopData>;

/// The object of a with statement.
struct BlockData {
  /// Null for the other case of the condition before.
  Ref Condition;
};
using Block = Box<BlockData>;

} // namespace

/// Return \p O as the condition of a loop or a block.
static Tensor toCondition(Trace &T, PyObject *O) {
  Value V = toValue(O);
  if (V.getInfo().Ty != yo::Bool)
    fail(PyExc_TypeError, "a condition has the type u1; use a comparison");
  return T.toTensor(V);
}

static Ref nextIteration(PyObject *Self) {
  LoopData &L = Loop::get(Self);
  Trace &T = Trace::get("loop()");
  yo::Kernel K = T.getKernel();
  if (L.State == LoopData::New) {
    L.State = LoopData::Open;
    return finish(T, L.Condition
                         ? K.beginWhile(toCondition(T, L.Condition), L.Count)
                         : K.beginLoop(L.Count));
  }
  if (L.State == LoopData::Open)
    K.endLoop();
  L.State = LoopData::Done;
  PyErr_SetNone(PyExc_StopIteration);
  throw Failure();
}

static Ref createLoop(PyObject *, PyObject *const *Args, Py_ssize_t Count,
                      PyObject *Names) {
  static constexpr const char *Known[] = {"count", "when"};
  PyObject *All[] = {Py_None, Py_None};
  parseArguments("loop", Known, 0, Args, Count, Names, All);
  Trace::get("loop()");
  LoopData L;
  if (All[0] != Py_None)
    L.Count = toSize(All[0]);
  if (All[1] != Py_None)
    L.Condition = Ref::share(All[1]);
  if (All[0] == Py_None && !L.Condition)
    fail(PyExc_TypeError, "a loop needs a count, a condition or both");
  return Loop::create(std::move(L));
}

//===----------------------------------------------------------------------===//
// Conditions
//===----------------------------------------------------------------------===//

static Ref createBlock(PyObject *, PyObject *Condition) {
  Trace::get("when()");
  return Block::create({Ref::share(Condition)});
}

static Ref createOther(PyObject *) {
  if (!Trace::get("other()").HasOpenIf)
    fail(PyExc_RuntimeError, "other() comes right after the block of a when()");
  return Block::create({nullptr});
}

static Ref enterBlock(PyObject *Self) {
  Trace &T = Trace::get("a condition");
  if (PyObject *Condition = Block::get(Self).Condition) {
    Tensor If = toCondition(T, Condition);
    T.getKernel().beginIf(If);
  } else {
    T.HasOpenIf = false;
    T.K.beginElse();
  }
  return none();
}

static Ref exitBlock(PyObject *Self, PyObject *const *, Py_ssize_t) {
  Trace &T = Trace::get("a condition");
  yo::Kernel K = T.getKernel();
  if (Block::get(Self).Condition)
    T.HasOpenIf = true;
  else
    K.endIf();
  return none();
}

void yothon::addFlow(PyObject *Module) {
  static PyType_Slot LoopSlots[] = {
      {Py_tp_dealloc, reinterpret_cast<void *>(Loop::free)},
      {Py_tp_iter, reinterpret_cast<void *>(PyObject_SelfIter)},
      {Py_tp_iternext, slot<nextIteration>()},
      {0, nullptr}};
  Loop::define(Module, "yothon.Loop", LoopSlots);
  static PyMethodDef BlockMethods[] = {method<enterBlock>("__enter__", nullptr),
                                       method<exitBlock>("__exit__", nullptr),
                                       {}};
  static PyType_Slot BlockSlots[] = {
      {Py_tp_dealloc, reinterpret_cast<void *>(Block::free)},
      {Py_tp_methods, BlockMethods},
      {0, nullptr}};
  Block::define(Module, "yothon.Block", BlockSlots);

  static PyMethodDef Functions[] = {
      method<createAxis>("axis", "Return all positions below a length."),
      method<createAxes>("axes", "Return an axis for each length."),
      method<createVariable>("var", "Return memory for one launch."),
      method<createLoop>("loop", "Repeat the body of a for statement in the "
                                 "kernel, as often as the count says and while "
                                 "a condition is true."),
      method<createBlock>("when", "Run a block of the kernel only if a "
                                  "condition is true."),
      method<createOther>("other", "Run a block if the condition of the when() "
                                   "before it is false."),
      {}};
  check(PyModule_AddFunctions(Module, Functions));
}
