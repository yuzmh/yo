//===- Kernel.cpp - Kernels, and what builds them -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// A call finds the compiled form for the types, lengths and constants of its
// arguments, and launches it. All that happens only once for each form is
// written in Python, in kernels.py: it opens a kernel, runs the body, and
// finishes it.
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include <bit>
#include <cstring>
#include <marshal.h>

using namespace yothon;

/// What Python catches to build a kernel again. If there is an array with it,
/// this has to be an argument.
static PyObject *Retry;

//===----------------------------------------------------------------------===//
// Compiled forms
//===----------------------------------------------------------------------===//

namespace {

/// An argument or a result of a compiled form.
struct Slot {
  ElementType Ty;
  Shape Dims;

  /// A number that each launch gets, instead of memory.
  bool IsNumber = false;
  bool IsWritten = false;
};
static_assert(std::is_trivially_copyable_v<Slot>);

struct Form {
  Ref Dev;
  yo::Kernel K;
  std::vector<Slot> In, Out;

  /// Arrays that the body used though they are no arguments.
  std::vector<NodeRef> Captures;

  /// Whether the function returns one array instead of a tuple.
  bool ReturnsOne = false;
};
using Compiled = Box<Form>;

} // namespace

/// Return the bits with which a kernel gets the number \p O.
static int64_t getBits(PyObject *O, ElementType Ty) {
  if (!isNumber(O))
    fail(PyExc_TypeError, "expected a number, not %s", Py_TYPE(O)->tp_name);
  if (Ty.isFloat()) {
    double X = PyFloat_AsDouble(O);
    if (PyErr_Occurred())
      throw Failure();
    return std::bit_cast<int64_t>(X);
  }
  if (PyFloat_Check(O))
    fail(PyExc_TypeError, "%R is no integer", O);
  return int64_t(PyLong_AsUnsignedLongLongMask(O));
}

/// Return the length \p N of a result. If it is dynamic, the arguments \p Args
/// for \p In tell it.
static int64_t findLength(int64_t N, const std::vector<Slot> &In,
                          const std::vector<yo::Buffer> &Args) {
  constexpr int64_t MostOffset = int64_t(1) << 38;
  auto Arg = Args.begin();
  for (const Slot &S : In) {
    if (S.IsNumber)
      continue;
    for (unsigned D = 0; D < S.Dims.Rank; ++D) {
      int64_t Other = S.Dims[D];
      if (yo::isDynamicSize(Other) && std::abs(Other - N) < MostOffset)
        return Arg->getDim(int(D)) + N - Other;
    }
    ++Arg;
  }
  return N;
}

/// Launch \p F with the arrays and numbers \p Args.
static Ref launch(const Form &F, yo::ListRef<PyObject *> Args) {
  if (Args.size() != F.In.size())
    fail(PyExc_TypeError, "the kernel has %zu arguments, not %zu", F.In.size(),
         Args.size());
  std::vector<yo::Buffer> Buffers;
  std::vector<int64_t> Numbers;
  Buffers.reserve(Args.size() + F.Captures.size() + F.Out.size() + 1);
  for (size_t I = 0; I < Args.size(); ++I) {
    if (F.In[I].IsNumber) {
      Numbers.push_back(getBits(Args[I], F.In[I].Ty));
      continue;
    }
    NodeRef &N = toMemory(Args[I]);
    if (N->Dev != F.Dev)
      fail(PyExc_ValueError, "the arrays are on different devices; use to()");
    if (F.In[I].IsWritten)
      makeUnique(N);
    Buffers.push_back(N->Memory->Data);
  }
  for (const NodeRef &N : F.Captures)
    Buffers.push_back(N->Memory->Data);

  NodeRef Bits;
  if (!Numbers.empty()) {
    Bits = upload(F.Dev, {yo::I64, Shape({int64_t(Numbers.size())})},
                  Numbers.data());
    Buffers.push_back(Bits->Memory->Data);
  }
  std::vector<NodeRef> Results;
  for (Slot S : F.Out) {
    for (unsigned D = 0; D < S.Dims.Rank; ++D) {
      if (yo::isDynamicSize(S.Dims[D]))
        S.Dims[D] = findLength(S.Dims[D], F.In, Buffers);
    }
    Results.push_back(allocate(F.Dev, {S.Ty, S.Dims}));
    Buffers.push_back(Results.back()->Memory->Data);
  }

  if (!yo::Kernel(F.K).launch(Buffers))
    failWithLastError();
  if (F.Out.empty())
    return none();
  if (F.ReturnsOne)
    return wrap(Results[0]);
  return createTuple(Results.size(),
                     [&](size_t I) { return wrap(Results[I]); });
}

/// Return the objects of the tuple \p Args.
static yo::ListRef<PyObject *> getItems(PyObject *Args) {
  return {&PyTuple_GET_ITEM(Args, 0), size_t(PyTuple_GET_SIZE(Args))};
}

static Ref callCompiled(PyObject *Self, PyObject *Args, PyObject *Names) {
  if (Names && PyDict_GET_SIZE(Names))
    fail(PyExc_TypeError, "a compiled kernel takes no names");
  return launch(Compiled::get(Self), getItems(Args));
}

//===----------------------------------------------------------------------===//
// Saved forms
//===----------------------------------------------------------------------===//

/// What a saved form begins with.
static constexpr std::string_view Magic = "YOTHON02";

static Ref save(PyObject *Self) {
  const Form &F = Compiled::get(Self);
  if (!F.Captures.empty())
    fail(PyExc_ValueError, "the kernel uses an array that is no argument, "
                           "which cannot be saved");
  std::vector<char> Code = yo::Kernel(F.K).save();
  if (Code.empty())
    failWithLastError();
  auto ToBytes = [](const auto &List) {
    return Ref::take(
        PyBytes_FromStringAndSize(reinterpret_cast<const char *>(List.data()),
                                  Py_ssize_t(List.size() * sizeof(List[0]))));
  };
  Ref All =
      Ref::take(PyTuple_Pack(4, ToBytes(F.In).get(), ToBytes(F.Out).get(),
                             toBool(F.ReturnsOne).get(), ToBytes(Code).get()));
  Ref Data = Ref::take(PyMarshal_WriteObjectToString(All, Py_MARSHAL_VERSION));
  return Ref::take(PySequence_Concat(ToBytes(Magic), Data));
}

static std::vector<Slot> readSlots(const char *Bytes, Py_ssize_t Size) {
  std::vector<Slot> Out(size_t(Size) / sizeof(Slot));
  if (Size)
    memcpy(static_cast<void *>(Out.data()), Bytes, Out.size() * sizeof(Slot));
  for (const Slot &S : Out) {
    if (S.Dims.Rank > yo::MaxRank)
      fail(PyExc_ValueError, "these bytes are no saved kernel");
  }
  return Out;
}

/// Return the form that save() wrote for a device.
static Ref load(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Dev, Bytes] = take<2>(Args, Count);
  char *Data;
  Py_ssize_t Size;
  check(PyBytes_AsStringAndSize(Bytes, &Data, &Size));
  if (!std::string_view(Data, size_t(Size)).starts_with(Magic))
    fail(PyExc_ValueError, "these bytes are no saved kernel");
  Ref All = Ref::take(PyMarshal_ReadObjectFromString(
      Data + Magic.size(), Size - Py_ssize_t(Magic.size())));
  const char *In, *Out, *Code;
  Py_ssize_t InSize, OutSize, CodeSize;
  int ReturnsOne;
  if (!PyTuple_Check(All) ||
      !PyArg_ParseTuple(All, "y#y#py#", &In, &InSize, &Out, &OutSize,
                        &ReturnsOne, &Code, &CodeSize))
    fail(PyExc_ValueError, "these bytes are no saved kernel");
  Form F = {Ref::share(Dev),
            DeviceBox::get(Dev).Ctx->loadKernel({Code, size_t(CodeSize)}),
            readSlots(In, InSize),
            readSlots(Out, OutSize),
            {},
            bool(ReturnsOne)};
  if (!F.K)
    failWithLastError();
  return Compiled::create(std::move(F));
}

//===----------------------------------------------------------------------===//
// Calls
//===----------------------------------------------------------------------===//

namespace {

/// What Python found out about a parameter.
struct Parameter {
  /// Whether it is a number that each launch gets.
  bool IsNumber;

  /// Whether the type of this number stands for a parameter of types.
  bool IsGeneric;

  /// A bit for each axis with a dynamic length.
  uint64_t Dynamic;
};

/// A kernel or a function. The class in Python has the rest.
struct FunctionData {
  /// The last one is for all other arguments too if HasRest is true. There are
  /// none before the first call.
  std::vector<Parameter> Params;
  bool HasRest = false;

  /// One object for all constants that are equal.
  Ref Constants;
  std::unordered_map<Key, Ref, KeyHash> Forms;

  const Parameter &getParameter(size_t I) const {
    return Params[std::min(I, Params.size() - 1)];
  }
};
using Function = Box<FunctionData>;

} // namespace

/// Return what a compiled form of \p F for \p Args depends on. Add those that
/// are no constants to \p Rest.
static Key getKey(FunctionData &F, yo::ListRef<PyObject *> Args,
                  std::vector<PyObject *> &Rest) {
  Key Id = {int64_t(Args.size())};
  auto Add = [&](int64_t Kind, int64_t X) {
    Id.push_back(Kind << 40);
    Id.push_back(X);
  };
  auto GetAddress = [](PyObject *O) {
    return int64_t(reinterpret_cast<intptr_t>(O));
  };
  for (size_t I = 0; I < Args.size(); ++I) {
    const Parameter &P = F.getParameter(I);
    PyObject *O = Args[I];
    if (Array::is(O)) {
      const NodeRef &N = Array::get(O).V.Array;
      if (!N)
        fail(PyExc_RuntimeError, "a value of a kernel is used after its end");
      const Shape &Dims = N->Facts.Dims;
      Rest.push_back(O);
      Add(1, N->Facts.Ty.getRaw());
      Add(Dims.Rank, GetAddress(N->Dev));
      for (unsigned D = 0; D < Dims.Rank; ++D)
        Id.push_back(P.Dynamic >> D & 1 ? -1 : Dims[D]);
    } else if (P.IsNumber && isNumber(O)) {
      Rest.push_back(O);
      Add(2, P.IsGeneric ? getNumberType(O).getRaw() : 0);
    } else if (PyFloat_CheckExact(O)) {
      Add(3, std::bit_cast<int64_t>(PyFloat_AS_DOUBLE(O)));
    } else {
      if (PyObject_CheckBuffer(O) && !PyBytes_Check(O))
        fail(PyExc_TypeError, "argument %zu is a %s; use device.array()", I + 1,
             Py_TYPE(O)->tp_name);
      // The dictionary keeps the object, so its address stays its own.
      PyObject *Known;
      Ref Typed = Ref::take(
          PyTuple_Pack(2, reinterpret_cast<PyObject *>(Py_TYPE(O)), O));
      check(PyDict_SetDefaultRef(F.Constants, Typed, O, &Known));
      Add(4, GetAddress(Known));
      Py_DECREF(Known);
    }
  }
  return Id;
}

/// Return the compiled form for the arguments \p Args, which Python makes if
/// there is none.
static Ref findForm(PyObject *Self, PyObject *Args,
                    std::vector<PyObject *> &Rest) {
  FunctionData &F = Function::get(Self);
  Key Id = getKey(F, getItems(Args), Rest);
  if (auto At = F.Forms.find(Id); At != F.Forms.end())
    return At->second;
  Ref New = Ref::take(PyObject_CallMethod(Self, "_build", "O", Args));
  if (!Compiled::is(New))
    fail(PyExc_TypeError, "_build() returns a compiled kernel");
  F.Forms.insert_or_assign(std::move(Id), New);
  return New;
}

static Ref callFunction(PyObject *Self, PyObject *Args, PyObject *Names) {
  FunctionData &F = Function::get(Self);
  const size_t Count = size_t(PyTuple_GET_SIZE(Args));
  const bool Fits = F.HasRest ? Count + 1 >= F.Params.size()
                              : Count == F.Params.size() && Count;
  // Python puts the arguments in order, and calls again if this is no part of
  // another kernel.
  if (Names || Trace::Current || !Fits)
    return Ref::take(PyObject_Call(
        Ref::take(PyObject_GetAttrString(Self, "_call")), Args, Names));
  // A body may call its function again, so the form has to stay.
  std::vector<PyObject *> Rest;
  Ref Found = findForm(Self, Args, Rest);
  return launch(Compiled::get(Found), Rest);
}

/// Return the compiled form for a tuple of arguments.
static Ref find(PyObject *Self, PyObject *Args) {
  std::vector<PyObject *> Rest;
  return findForm(Self, Args, Rest);
}

static Ref clear(PyObject *Self) {
  Function::get(Self).Forms.clear();
  PyDict_Clear(Function::get(Self).Constants);
  return none();
}

/// Set the parameters: whether the last one takes the rest, and three facts for
/// each of them.
static Ref setParameters(PyObject *Self, PyObject *const *Args,
                         Py_ssize_t Count) {
  FunctionData &F = Function::get(Self);
  F.HasRest = PyObject_IsTrue(Args[0]);
  F.Params.clear();
  for (Py_ssize_t I = 1; I + 2 < Count; I += 3)
    F.Params.push_back({bool(toSize(Args[I])), bool(toSize(Args[I + 1])),
                        uint64_t(toSize(Args[I + 2]))});
  return none();
}

static Ref createFunction(PyTypeObject *Type, PyObject *, PyObject *) {
  FunctionData F;
  F.Constants = Ref::take(PyDict_New());
  return Function::create(Type, std::move(F));
}

//===----------------------------------------------------------------------===//
// Open kernels
//===----------------------------------------------------------------------===//

Tensor Trace::toTensor(const Value &V) {
  if (V.Size)
    return K.getSizeValue(V.Size);
  if (!V.Array)
    return V.Traced;
  for (auto &[N, T] : Captures) {
    if (N == V.Array)
      return T;
  }
  evaluate(*V.Array);
  if (V.Array->Dev != Dev)
    fail(PyExc_ValueError, "an array of another device is used in a kernel");
  PyErr_SetObject(Retry, wrap(V));
  throw Failure();
}

void Trace::setWritten(const Value &V) {
  if (V.Memory == NoMemory)
    fail(PyExc_TypeError, "only arguments of the kernel and yo.var() can be "
                          "changed; this is a value");
  if (V.Memory >= 0)
    IsWritten[size_t(V.Memory)] = true;
}

/// Return \p X for Python, or throw the first mistake of the kernel.
static Ref finish(Trace &T, Tensor X, int Memory = NoMemory) {
  if (!X) {
    T.K.compile();
    failWithLastError();
  }
  return wrap(Value(X, Memory));
}

/// Open a kernel for a device, with a name.
static Ref begin(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Dev, Name] = take<2>(Args, Count);
  auto *T = new Trace{Ref::share(Dev), DeviceBox::get(Dev).Ctx->createKernel()};
  Trace::Current = T;
  T->K.setName(PyUnicode_AsUTF8(Name));
  return none();
}

/// Close the open kernel, if there is one.
static Ref end(PyObject *) {
  delete std::exchange(Trace::Current, nullptr);
  return none();
}

/// Add an argument with a type and a shape.
static Ref addArgument(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Ty, Dims] = take<2>(Args, Count);
  Trace &T = Trace::get();
  if (T.HasVariables) {
    PyErr_SetNone(Retry);
    throw Failure();
  }
  T.IsWritten.push_back(false);
  return finish(T, T.K.addArgument(toType(Ty), toShape(Dims)),
                int(T.IsWritten.size()) - 1);
}

/// Add an argument for an array that the body uses.
static Ref capture(PyObject *, PyObject *O) {
  Trace &T = Trace::get();
  NodeRef N = Array::get(O).V.Array;
  T.Captures.push_back({N, T.K.addArgument(N->Facts.Ty, N->Facts.Dims)});
  return none();
}

static Ref createSize(PyObject *) {
  return fromSize(Trace::get().K.createDynamicSize());
}

/// Compile the open kernel. The parameters are arguments, or types for numbers.
static Ref compile(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [In, Out, ReturnsOne] = take<3>(Args, Count);
  Trace &T = Trace::get();
  Form F = {
      T.Dev, T.getKernel(), {}, {}, {}, bool(PyObject_IsTrue(ReturnsOne))};
  auto Read = [&](PyObject *List, std::vector<Slot> &To) {
    for (PyObject *O : getItems(List)) {
      if (DType::is(O)) {
        To.push_back({DType::get(O), {}, /*IsNumber=*/true});
        continue;
      }
      const Value &V = Array::get(O).V;
      Info Facts = V.getInfo();
      To.push_back(
          {Facts.Ty, Facts.Dims, false, T.IsWritten[size_t(V.Memory)]});
    }
  };
  Read(In, F.In);
  Read(Out, F.Out);
  for (auto &[N, X] : T.Captures)
    F.Captures.push_back(N);
  if (!F.K.compile())
    failWithLastError();
  return Compiled::create(std::move(F));
}

static Ref isInKernel(PyObject *) { return toBool(Trace::Current); }

//===----------------------------------------------------------------------===//
// Axes, variables and loops
//===----------------------------------------------------------------------===//

static Ref createAxis(PyObject *, PyObject *Size) {
  Trace &T = Trace::get();
  return finish(T, T.getKernel().createAxis(toSize(Size)));
}

static Ref createVariable(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Dims, Ty] = take<2>(Args, Count);
  Trace &T = Trace::get();
  T.HasVariables = true;
  return finish(T, T.getKernel().createVariable(toType(Ty), toShape(Dims)),
                VariableMemory);
}

/// Return the values \p Args of the open kernel.
static std::vector<Tensor> toTensors(PyObject *const *Args, Py_ssize_t Count) {
  std::vector<Tensor> Out;
  for (Py_ssize_t I = 0; I < Count; ++I)
    Out.push_back(Trace::get().toTensor(toValue(Args[I])));
  return Out;
}

/// Return the element that comes first as a tensor over some axes.
static Ref bindAxes(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  std::vector<Tensor> In = toTensors(Args, Count);
  if (In.empty())
    fail(PyExc_TypeError, "bind() needs a value");
  Trace &T = Trace::get();
  T.getKernel();
  return finish(T, bind(In[0], {In.data() + 1, In.size() - 1}));
}

/// Combine a value over some axes. The code of the operation comes first.
static Ref reduceAxes(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  std::vector<Tensor> In = toTensors(Args + 1, Count - 1);
  Trace &T = Trace::get();
  T.getKernel();
  return finish(T, reduce(BinaryOp(toSize(Args[0])), In[0],
                          {In.data() + 1, In.size() - 1}));
}

/// Return \p O as the condition of a loop or a block.
static Tensor toCondition(Trace &T, PyObject *O) {
  Value V = toValue(O);
  if (V.getInfo().Ty != yo::Bool)
    fail(PyExc_TypeError, "a condition has the type u1; use a comparison");
  return T.toTensor(V);
}

/// Begin a loop with a count, a condition or both.
static Ref beginLoop(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Most, If] = take<2>(Args, Count);
  Trace &T = Trace::get();
  int64_t N = Most == Py_None ? INT64_MAX : toSize(Most);
  if (If == Py_None)
    return finish(T, T.getKernel().beginLoop(N));
  Tensor Condition = toCondition(T, If);
  return finish(T, T.getKernel().beginWhile(Condition, N));
}

static Ref endLoop(PyObject *) {
  Trace::get().getKernel().endLoop();
  return none();
}

static Ref beginIf(PyObject *, PyObject *O) {
  Trace &T = Trace::get();
  Tensor If = toCondition(T, O);
  T.getKernel().beginIf(If);
  return none();
}

/// End the block of a condition, which may still get another case.
static Ref leaveIf(PyObject *) {
  Trace::get().getKernel();
  Trace::get().HasOpenIf = true;
  return none();
}

static Ref beginElse(PyObject *) {
  Trace &T = Trace::get();
  if (!std::exchange(T.HasOpenIf, false))
    fail(PyExc_RuntimeError, "other() comes right after the block of a when()");
  T.K.beginElse();
  return none();
}

static Ref endElse(PyObject *) {
  Trace::get().getKernel().endIf();
  return none();
}

//===----------------------------------------------------------------------===//
// Module
//===----------------------------------------------------------------------===//

static Ref getText(PyObject *Self, void *) {
  return Ref::take(
      PyUnicode_FromString(Compiled::get(Self).K.getText().c_str()));
}
static Ref getSteps(PyObject *Self, void *) {
  return Ref::take(PyLong_FromLong(long(Compiled::get(Self).K.getNumSteps())));
}
static Ref getTempBytes(PyObject *Self, void *) {
  return Ref::take(PyLong_FromSize_t(Compiled::get(Self).K.getTempSize()));
}

void yothon::addKernel(PyObject *Module) {
  // No handler for the errors of a body should catch this one.
  Retry = PyErr_NewException("yothon.Retry", PyExc_BaseException, nullptr);
  check(PyModule_AddObjectRef(Module, "_Retry", Retry));

  static PyMethodDef FunctionMethods[] = {
      method<find>("_find"),
      method<setParameters>("_set_parameters"),
      method<clear>("clear", "Forget all compiled forms."),
      {}};
  static PyType_Slot FunctionSlots[] = {
      {Py_tp_new, slot<createFunction>()},
      {Py_tp_dealloc, reinterpret_cast<void *>(Function::free)},
      {Py_tp_call, slot<callFunction>()},
      {Py_tp_methods, FunctionMethods},
      {0, nullptr}};
  Function::define(Module, "yothon._Function", FunctionSlots,
                   Py_TPFLAGS_BASETYPE);

  static PyGetSetDef Properties[] = {
      {"text", Guarded<getText>, nullptr, "The kernel as MLIR.", nullptr},
      {"steps", Guarded<getSteps>, nullptr, "The number of steps.", nullptr},
      {"temp_bytes", Guarded<getTempBytes>, nullptr,
       "The bytes of temporary memory.", nullptr},
      {}};
  static PyMethodDef Methods[] = {
      method<save>("save", "Return the kernel as bytes for Device.load()."),
      {}};
  static PyType_Slot Slots[] = {
      {Py_tp_doc, const_cast<char *>("A function that is ready to run for some "
                                     "types, lengths and constants.")},
      {Py_tp_dealloc, reinterpret_cast<void *>(Compiled::free)},
      {Py_tp_call, slot<callCompiled>()},
      {Py_tp_getset, Properties},
      {Py_tp_methods, Methods},
      {0, nullptr}};
  Compiled::define(Module, "yothon.Compiled", Slots);

  static PyMethodDef Functions[] = {
      method<load>("_load"),
      method<begin>("_begin"),
      method<end>("_end"),
      method<addArgument>("_argument"),
      method<capture>("_capture"),
      method<createSize>("_size"),
      method<compile>("_compile"),
      method<reduceAxes>("_reduce_axes"),
      method<beginLoop>("_begin_loop"),
      method<endLoop>("_end_loop"),
      method<beginIf>("_begin_if"),
      method<leaveIf>("_leave_if"),
      method<beginElse>("_begin_else"),
      method<endElse>("_end_else"),
      method<createVariable>("_var"),
      method<createAxis>("axis", "Return all positions below a length."),
      method<bindAxes>("bind", "Return the tensor with an element for each "
                               "index of the axes."),
      method<isInKernel>("in_kernel", "Whether a kernel is being built."),
      {}};
  check(PyModule_AddFunctions(Module, Functions));
}
