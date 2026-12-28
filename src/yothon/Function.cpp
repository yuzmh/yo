//===- Function.cpp - Kernels and functions written in Python -------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// The body runs once for each combination of types, lengths and constants, and
// adds its operations to a kernel, which is a Variant.
//
//===----------------------------------------------------------------------===//

#include "Function.h"
#include "Trace.h"
#include <bit>
#include <cstring>

using namespace yothon;

//===----------------------------------------------------------------------===//
// Traces
//===----------------------------------------------------------------------===//

Trace::Trace(Ref Device) : Dev(std::move(Device)) {
  K = DeviceBox::get(Dev).Ctx->createKernel();
  Current = this;
}

Tensor Trace::toTensor(const Value &V) {
  if (V.Size)
    return K.getSizeValue(V.Size);
  if (!V.Array)
    return V.Traced;

  evaluate(*V.Array);
  if (V.Array->Dev != Dev)
    fail(PyExc_ValueError, "an array of another device is used in a kernel");
  auto At = std::find_if(Captures.begin(), Captures.end(),
                         [&](auto &X) { return X.first == V.Array; });
  if (At != Captures.end() && At->second)
    return At->second;
  // The next try has an argument for it. Until then, only its shape matters.
  // The stand-in belongs to the innermost loop, so each use gets its own.
  NeedsRetry = true;
  Info Facts = V.Array->Facts;
  Tensor T = emit(getKernel(), {OpKind::Number, 0, {1}}, {}, {Facts.Ty, {}});
  Op Extend = {OpKind::Broadcast, 0, {Facts.Dims.begin(), Facts.Dims.end()}};
  if (Facts.Dims.Rank)
    T = emit(getKernel(), Extend, {T}, Facts);
  if (At == Captures.end())
    Captures.push_back({V.Array, Tensor()});
  return T;
}

void Trace::setWritten(const Value &V) {
  if (V.Memory == NoMemory)
    fail(PyExc_TypeError, "only arguments of the kernel and yo.var() can be "
                          "changed; this is a value");
  if (V.Memory >= 0)
    IsWritten[size_t(V.Memory)] = true;
}

//===----------------------------------------------------------------------===//
// Launches
//===----------------------------------------------------------------------===//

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

Ref Variant::launch(PyObject *const *Args, size_t Count) {
  if (Count != In.size())
    fail(PyExc_TypeError, "the kernel has %zu arguments, not %zu", In.size(),
         Count);
  std::vector<yo::Buffer> Buffers;
  std::vector<int64_t> Numbers;
  Buffers.reserve(Count + Captures.size() + Out.size() + 1);
  for (size_t I = 0; I < Count; ++I) {
    if (In[I].IsNumber) {
      Numbers.push_back(getBits(Args[I], In[I].Ty));
      continue;
    }
    NodeRef &N = toMemory(Args[I]);
    if (N->Dev != Dev)
      fail(PyExc_ValueError, "the arrays are on different devices; use to()");
    if (In[I].IsWritten)
      makeUnique(N);
    Buffers.push_back(N->Memory->Data);
  }
  for (const NodeRef &N : Captures)
    Buffers.push_back(N->Memory->Data);

  NodeRef Bits;
  if (!Numbers.empty()) {
    Shape Length;
    Length.push(int64_t(Numbers.size()));
    Bits = upload(Dev, {yo::I64, Length}, Numbers.data());
    Buffers.push_back(Bits->Memory->Data);
  }

  // The arguments tell the dynamic lengths of the results.
  auto GetLength = [&](int64_t N) {
    constexpr int64_t MostOffset = int64_t(1) << 38;
    for (size_t I = 0, Next = 0; yo::isDynamicSize(N) && I < Count; ++I) {
      if (In[I].IsNumber)
        continue;
      yo::Buffer B = Buffers[Next++];
      for (unsigned D = 0; D < In[I].Dims.Rank; ++D) {
        int64_t Other = In[I].Dims[D];
        if (yo::isDynamicSize(Other) && std::abs(Other - N) < MostOffset)
          return B.getDim(int(D)) + N - Other;
      }
    }
    return N;
  };
  std::vector<NodeRef> Results;
  for (const Slot &S : Out) {
    Shape Dims;
    for (int64_t N : S.Dims)
      Dims.push(GetLength(N));
    Results.push_back(allocate(Dev, {S.Ty, Dims}));
    Buffers.push_back(Results.back()->Memory->Data);
  }

  if (!K.launch(Buffers))
    failWithLastError();
  if (Results.empty())
    return none();
  if (ReturnsOne)
    return wrap(Results[0]);
  Ref All = Ref::take(PyTuple_New(Py_ssize_t(Results.size())));
  for (size_t I = 0; I < Results.size(); ++I)
    PyTuple_SET_ITEM(All.get(), Py_ssize_t(I), wrap(Results[I]).release());
  return All;
}

//===----------------------------------------------------------------------===//
// Parameters
//===----------------------------------------------------------------------===//

namespace {

/// What an annotation says about a length.
struct Length {
  enum { Known, Dynamic, Parameter } Kind;
  int64_t Size = 0;
  Ref Name = nullptr;
};

/// A parameter of a function.
struct Parameter {
  Ref Name, Default;
  enum {
    Any,    ///< An array, or a constant of any type.
    Memory, ///< An array with a type and lengths.
    Number  ///< A number that each launch gets, or an array without axes.
  } Kind = Any;

  /// The type or its parameter, or null if there is none.
  Ref Type;
  std::vector<Length> Dims;
  bool HasAnyShape = false;
};

/// A kernel or a function in Python.
struct FunctionData {
  Ref Body, Name;
  bool IsKernel;

  /// The positions of the last parameters if there is one for any number.
  bool HasRest = false;
  bool IsParsed = false;
  std::vector<Parameter> Params;

  /// One object for all constants that are equal.
  Ref Constants;
  std::unordered_map<Key, std::shared_ptr<Variant>, KeyHash> Variants;
};

using FunctionBox = Box<FunctionData>;
using Compiled = Box<std::shared_ptr<Variant>>;

} // namespace

static bool isTypeVar(PyObject *O) {
  return !strcmp(Py_TYPE(O)->tp_name, "typing.TypeVar") ||
         !strcmp(Py_TYPE(O)->tp_name, "TypeVar");
}

static Ref getAttribute(PyObject *O, const char *Name) {
  return Ref::take(PyObject_GetAttrString(O, Name));
}

/// Read the annotation \p Note of \p P.
static void parseNote(Parameter &P, PyObject *Note) {
  if (DType::is(Note) || isTypeVar(Note)) {
    P.Kind = Parameter::Number;
    P.Type = Ref::share(Note);
    return;
  }
  if (Note == reinterpret_cast<PyObject *>(Array::Type)) {
    P.Kind = Parameter::Memory;
    P.HasAnyShape = true;
    return;
  }
  if (!Py_IS_TYPE(Note, &Py_GenericAliasType) ||
      getAttribute(Note, "__origin__") !=
          reinterpret_cast<PyObject *>(Array::Type))
    return;

  P.Kind = Parameter::Memory;
  Ref Args = getAttribute(Note, "__args__");
  P.Type = Ref::share(PyTuple_GET_ITEM(Args.get(), 0));
  if (!isTypeVar(P.Type))
    P.Type = getDType(toType(P.Type));
  for (Py_ssize_t I = 1; I < PyTuple_GET_SIZE(Args.get()); ++I) {
    PyObject *N = PyTuple_GET_ITEM(Args.get(), I);
    if (N == Py_Ellipsis)
      P.HasAnyShape = true;
    else if (PyUnicode_Check(N))
      P.Dims.push_back({Length::Dynamic, 0, Ref::share(N)});
    else if (isTypeVar(N))
      P.Dims.push_back({Length::Parameter, 0, Ref::share(N)});
    else
      P.Dims.push_back({Length::Known, toSize(N)});
  }
  if (P.HasAnyShape && !P.Dims.empty())
    fail(PyExc_TypeError, "... stands for all axes, so it is alone");
}

/// Read the signature. The annotations may use names that come after the
/// function, so this waits for the first call.
static void parseSignature(FunctionData &F) {
  if (F.IsParsed)
    return;
  Ref Inspect = Ref::take(PyImport_ImportModule("inspect"));
  Ref GetNotes = getAttribute(Inspect, "get_annotations");
  Ref Args = Ref::take(PyTuple_Pack(1, F.Body.get()));
  Ref Named = Ref::take(Py_BuildValue("{s:O}", "eval_str", Py_True));
  Ref Notes = Ref::take(PyObject_Call(GetNotes, Args, Named));
  Ref Signature =
      Ref::take(PyObject_CallMethod(Inspect, "signature", "O", F.Body.get()));
  Ref Known = getAttribute(Signature, "parameters");
  Ref List = Ref::take(PyMapping_Values(Known));
  Ref Empty = getAttribute(Inspect, "_empty");

  F.Params.clear();
  F.HasRest = false;
  for (Py_ssize_t I = 0; I < PyList_GET_SIZE(List.get()); ++I) {
    PyObject *Item = PyList_GET_ITEM(List.get(), I);
    Parameter P;
    P.Name = getAttribute(Item, "name");
    P.Default = getAttribute(Item, "default");
    if (P.Default == Empty)
      P.Default = nullptr;
    long Kind = PyLong_AsLong(getAttribute(Item, "kind"));
    if (Kind == 4 || F.HasRest)
      fail(PyExc_TypeError, "%U: parameters after *%s are not supported",
           F.Name.get(), "args");
    F.HasRest = Kind == 2;
    if (PyObject *Note = PyDict_GetItemWithError(Notes, P.Name))
      parseNote(P, Note);
    else if (PyErr_Occurred())
      throw Failure();
    F.Params.push_back(std::move(P));
  }
  F.IsParsed = true;
}

/// Return the arguments of a call in the order of the parameters.
static std::vector<PyObject *> bindArguments(FunctionData &F,
                                             PyObject *const *Args,
                                             size_t Count, PyObject *Names) {
  size_t Fixed = F.Params.size() - F.HasRest;
  if (Count > Fixed && !F.HasRest)
    fail(PyExc_TypeError, "%U() takes %zu arguments, not %zu", F.Name.get(),
         Fixed, Count);
  std::vector<PyObject *> Out(Args, Args + Count);
  if (Count < Fixed)
    Out.resize(Fixed);
  Py_ssize_t More = Names ? PyTuple_GET_SIZE(Names) : 0;
  for (Py_ssize_t K = 0; K < More; ++K) {
    PyObject *Name = PyTuple_GET_ITEM(Names, K);
    size_t I = 0;
    while (I < Fixed && PyUnicode_Compare(Name, F.Params[I].Name))
      ++I;
    if (I == Fixed || Out[I])
      fail(PyExc_TypeError, "%U() got an unexpected or repeated argument '%U'",
           F.Name.get(), Name);
    Out[I] = Args[Count + size_t(K)];
  }
  for (size_t I = 0; I < Fixed; ++I) {
    if (!Out[I])
      Out[I] = F.Params[I].Default;
    if (!Out[I])
      fail(PyExc_TypeError, "%U() needs the argument '%U'", F.Name.get(),
           F.Params[I].Name.get());
  }
  return Out;
}

//===----------------------------------------------------------------------===//
// Types and lengths as parameters
//===----------------------------------------------------------------------===//

using BindingList = std::vector<std::pair<Ref, Ref>>;

/// Let \p Param stand for \p Bound, or check that it does already.
static void bindParameter(BindingList &All, const Ref &Param, Ref Bound) {
  for (auto &[Other, Old] : All) {
    if (Other != Param)
      continue;
    if (check(PyObject_RichCompareBool(Old, Bound, Py_NE)))
      fail(PyExc_TypeError, "%S stands for both %S and %S", Param.get(),
           Old.get(), Bound.get());
    return;
  }

  // A type may be limited to one, or to some of them.
  if (DType::is(Bound)) {
    Ref Limit = getAttribute(Param, "__bound__");
    if (Limit == Py_None ||
        (PyTuple_Check(Limit) && !PyTuple_GET_SIZE(Limit.get())))
      Limit = getAttribute(Param, "__constraints__");
    if (DType::is(Limit))
      Limit = Ref::take(PyTuple_Pack(1, Limit.get()));
    if (PyTuple_Check(Limit) && PyTuple_GET_SIZE(Limit.get()) &&
        !check(PySequence_Contains(Limit, Bound)))
      fail(PyExc_TypeError, "%S cannot be %S", Param.get(), Bound.get());
  }
  All.push_back({Param, std::move(Bound)});
}

/// Check that an array with \p Facts fits \p P, and add what its parameters
/// stand for to \p All. The length of a dynamic axis comes from \p GetSize.
template <typename FnTy>
static Shape matchArray(const Parameter &P, const Info &Facts, BindingList &All,
                        FnTy GetSize) {
  if (P.Type) {
    if (isTypeVar(P.Type))
      bindParameter(All, P.Type, getDType(Facts.Ty));
    else if (DType::get(P.Type) != Facts.Ty)
      fail(PyExc_TypeError, "'%U' has the type %s, not %s", P.Name.get(),
           getName(DType::get(P.Type)).c_str(), getName(Facts.Ty).c_str());
  }
  Shape Out = Facts.Dims;
  if (P.Kind == Parameter::Any || P.HasAnyShape)
    return Out;
  if (P.Dims.size() != Facts.Dims.Rank)
    fail(PyExc_TypeError, "'%U' has %zu axes, not %u", P.Name.get(),
         P.Dims.size(), Facts.Dims.Rank);
  for (unsigned I = 0; I < Out.Rank; ++I) {
    const Length &L = P.Dims[I];
    if (L.Kind == Length::Known && L.Size != Out[I])
      fail(PyExc_ValueError, "axis %u of '%U' has the length %lld, not %lld", I,
           P.Name.get(), (long long)L.Size, (long long)Out[I]);
    if (L.Kind == Length::Parameter)
      bindParameter(All, L.Name, fromSize(Out[I]));
    if (L.Kind == Length::Dynamic)
      Out[I] = GetSize(L.Name, Out[I]);
  }
  return Out;
}

/// Return \p Body, whose variables that are parameters in \p All have what
/// these stand for.
static Ref specialize(const Ref &Body, const BindingList &All) {
  PyObject *Closure =
      PyFunction_Check(Body.get()) ? PyFunction_GetClosure(Body) : nullptr;
  if (All.empty() || !Closure)
    return Body;
  Ref Cells = Ref::take(PyTuple_New(PyTuple_GET_SIZE(Closure)));
  for (Py_ssize_t I = 0; I < PyTuple_GET_SIZE(Closure); ++I) {
    Ref Cell = Ref::share(PyTuple_GET_ITEM(Closure, I));
    PyObject *Contents = PyCell_GET(Cell.get());
    for (auto &[Param, Bound] : All) {
      if (Contents == Param)
        Cell = Ref::take(PyCell_New(Bound));
    }
    PyTuple_SET_ITEM(Cells.get(), I, Cell.release());
  }
  Ref New = Ref::take(PyFunction_NewWithQualName(
      PyFunction_GetCode(Body), PyFunction_GetGlobals(Body), nullptr));
  check(PyFunction_SetClosure(New, Cells));
  return New;
}

/// Return the type of the number \p O for the parameter \p P.
static ElementType matchNumber(const Parameter &P, PyObject *O,
                               BindingList &All) {
  if (!isTypeVar(P.Type))
    return DType::get(P.Type);
  for (auto &[Param, Bound] : All) {
    if (Param == P.Type)
      return DType::get(Bound);
  }
  ElementType Ty = getNumberType(O);
  bindParameter(All, P.Type, getDType(Ty));
  return Ty;
}

//===----------------------------------------------------------------------===//
// Bodies
//===----------------------------------------------------------------------===//

/// Return the results \p Result of the body as a list.
static std::vector<Ref> getResults(FunctionData &F, const Ref &Result) {
  std::vector<Ref> Out;
  if (F.IsKernel) {
    if (Result != Py_None)
      fail(PyExc_TypeError, "a kernel stores its results into arguments; "
                            "yo.func returns values");
    return Out;
  }
  if (!PyTuple_Check(Result)) {
    Out.push_back(Result);
    return Out;
  }
  for (Py_ssize_t I = 0; I < PyTuple_GET_SIZE(Result.get()); ++I)
    Out.push_back(Ref::share(PyTuple_GET_ITEM(Result.get(), I)));
  return Out;
}

/// Run the body for the arguments \p Args, and add it to \p T. In the second
/// try, \p V has the captures and results of the first one.
static void traceBody(FunctionData &F, const std::vector<PyObject *> &Args,
                      Trace &T, Variant &V) {
  const bool IsSecond = !V.Captures.empty() || !V.Out.empty();
  T.K.setName(PyUnicode_AsUTF8(F.Name));
  V.K = T.K;
  V.In.clear();

  std::vector<std::pair<Ref, int64_t>> Lengths;
  auto GetSize = [&](const Ref &Name, int64_t) {
    for (auto &[Other, Size] : Lengths) {
      if (!PyUnicode_Compare(Other, Name))
        return Size;
    }
    Lengths.push_back({Name, T.K.createDynamicSize()});
    return Lengths.back().second;
  };
  auto GetParam = [&](size_t I) -> const Parameter & {
    return F.Params[std::min(I, F.Params.size() - 1)];
  };

  // Arrays come first, as they tell the types of numbers.
  Ref Values = Ref::take(PyTuple_New(Py_ssize_t(Args.size())));
  std::vector<std::pair<size_t, Slot>> Slots;
  auto SetValue = [&](size_t I, Ref X) {
    PyTuple_SET_ITEM(Values.get(), Py_ssize_t(I), X.release());
  };
  for (size_t I = 0; I < Args.size(); ++I) {
    if (!Array::is(Args[I]))
      continue;
    Info Facts = Array::get(Args[I]).V.getInfo();
    Facts.Dims = matchArray(GetParam(I), Facts, T.Bindings, GetSize);
    Tensor Arg = T.K.addArgument(Facts.Ty, Facts.Dims);
    if (!Arg) {
      T.K.compile();
      failWithLastError();
    }
    SetValue(I, wrap(Value(Arg, int(T.IsWritten.size()))));
    T.IsWritten.push_back(false);
    Slots.push_back({I, {Facts.Ty, Facts.Dims}});
  }
  for (NodeRef &N : V.Captures)
    T.Captures.push_back({N, T.K.addArgument(N->Facts.Ty, N->Facts.Dims)});

  std::vector<size_t> Numbers;
  for (size_t I = 0; I < Args.size(); ++I) {
    if (GetParam(I).Kind == Parameter::Number && !Array::is(Args[I]))
      Numbers.push_back(I);
    else if (!Array::is(Args[I]))
      SetValue(I, Ref::share(Args[I]));
  }
  if (!Numbers.empty()) {
    Tensor All = T.K.addArgument(yo::I64, {int64_t(Numbers.size())});
    for (size_t N = 0; N < Numbers.size(); ++N) {
      size_t I = Numbers[N];
      ElementType Ty = matchNumber(GetParam(I), Args[I], T.Bindings);
      Tensor X = All.at({T.K.getInt(yo::Index, int64_t(N))});
      X = cast(Ty.isFloat() ? bitCast(X, yo::F64) : X, Ty);
      SetValue(I, wrap(Value(X)));
      Slots.push_back({I, {Ty, {}, /*IsNumber=*/true}});
    }
  }
  std::vector<Tensor> Places;
  for (Slot &S : V.Out)
    Places.push_back(T.K.addArgument(S.Ty, S.Dims));

  Ref Result =
      Ref::take(PyObject_CallObject(specialize(F.Body, T.Bindings), Values));
  std::vector<Ref> Results = getResults(F, Result);
  V.ReturnsOne = !PyTuple_Check(Result);
  // Results that are known only now need another try if there are variables.
  T.NeedsRetry |= !IsSecond && T.HasVariables && !Results.empty();
  V.Out.clear();
  for (size_t I = 0; I < Results.size(); ++I) {
    Value X = toValue(Results[I]);
    Tensor From = T.toTensor(X);
    Info Facts = Value(From).getInfo();
    V.Out.push_back({Facts.Ty, Facts.Dims});
    if (T.NeedsRetry)
      continue;
    yo::Kernel K = T.getKernel();
    store(I < Places.size() ? Places[I] : K.addArgument(Facts.Ty, Facts.Dims),
          From);
  }
  V.Captures.clear();
  for (auto &[N, X] : T.Captures)
    V.Captures.push_back(N);

  std::sort(Slots.begin(), Slots.end(),
            [](auto &A, auto &B) { return A.first < B.first; });
  size_t Next = 0;
  for (auto &[I, S] : Slots) {
    if (!S.IsNumber)
      S.IsWritten = T.IsWritten[Next++];
    V.In.push_back(S);
  }
}

static std::shared_ptr<Variant> compile(FunctionData &F,
                                        const std::vector<PyObject *> &Args) {
  auto V = std::make_shared<Variant>();
  std::vector<Value> Arrays;
  for (PyObject *O : Args) {
    if (Array::is(O))
      Arrays.push_back(Array::get(O).V);
  }
  V->Dev = getDevice(Arrays);
  if (!V->Dev)
    fail(PyExc_TypeError, "%U() needs an array, which tells the device",
         F.Name.get());

  bool IsDone = false;
  for (int Try = 0; Try < 2 && !IsDone; ++Try) {
    Trace T(V->Dev);
    traceBody(F, Args, T, *V);
    T.getKernel();
    IsDone = !T.NeedsRetry;
  }
  if (!IsDone)
    fail(PyExc_RuntimeError, "%U() uses other arrays each time that it runs",
         F.Name.get());
  if (!V->K.compile())
    failWithLastError();
  return V;
}

/// Run the body with the values \p Args as a part of the open kernel.
static Ref callInKernel(FunctionData &F, const std::vector<PyObject *> &Args) {
  Trace &T = *Trace::Current;
  BindingList Bindings;
  std::vector<std::pair<Ref, int64_t>> Lengths;
  auto GetSize = [&](const Ref &Name, int64_t Size) {
    for (auto &[Other, Old] : Lengths) {
      if (!PyUnicode_Compare(Other, Name) && Old != Size)
        fail(PyExc_ValueError, "the length '%U' has two values", Name.get());
    }
    Lengths.push_back({Name, Size});
    return Size;
  };
  Ref Values = Ref::take(PyTuple_New(Py_ssize_t(Args.size())));
  for (int Pass = 0; Pass < 2; ++Pass) {
    for (size_t I = 0; I < Args.size(); ++I) {
      const Parameter &P = F.Params[std::min(I, F.Params.size() - 1)];
      if (Array::is(Args[I]) != !Pass)
        continue;
      Ref X = Ref::share(Args[I]);
      if (!Pass)
        matchArray(P, Array::get(X).V.getInfo(), Bindings, GetSize);
      else if (P.Kind == Parameter::Number)
        X = wrap(createNumber(X, matchNumber(P, X, Bindings)));
      PyTuple_SET_ITEM(Values.get(), Py_ssize_t(I), X.release());
    }
  }
  Ref Body = specialize(F.Body, Bindings);
  std::swap(T.Bindings, Bindings);
  PyObject *Result = PyObject_CallObject(Body, Values);
  std::swap(T.Bindings, Bindings);
  return Ref::take(Result);
}

//===----------------------------------------------------------------------===//
// Calls
//===----------------------------------------------------------------------===//

/// Return what a compiled form of \p F depends on.
static Key getKey(FunctionData &F, const std::vector<PyObject *> &Args) {
  Key Id = {int64_t(Args.size())};
  for (size_t I = 0; I < Args.size(); ++I) {
    const Parameter &P = F.Params[std::min(I, F.Params.size() - 1)];
    PyObject *O = Args[I];
    if (Array::is(O)) {
      const NodeRef &N = Array::get(O).V.Array;
      if (!N)
        fail(PyExc_RuntimeError, "a value of a kernel is used after its end");
      const Shape &Dims = N->Facts.Dims;
      Id.push_back(int64_t(1) << 40 | N->Facts.Ty.getRaw());
      Id.push_back(int64_t(reinterpret_cast<intptr_t>(N->Dev.get())));
      Id.push_back(Dims.Rank);
      for (unsigned D = 0; D < Dims.Rank; ++D)
        Id.push_back(D < P.Dims.size() && P.Dims[D].Kind == Length::Dynamic
                         ? -1
                         : Dims[D]);
    } else if (P.Kind == Parameter::Number && isNumber(O)) {
      // It only matters if it tells what a parameter stands for.
      ElementType Ty = isTypeVar(P.Type) ? getNumberType(O) : ElementType();
      Id.push_back(int64_t(2) << 40 | Ty.getRaw());
    } else if (PyFloat_CheckExact(O)) {
      Id.insert(Id.end(), {int64_t(3) << 40,
                           std::bit_cast<int64_t>(PyFloat_AS_DOUBLE(O))});
    } else {
      if (PyObject_CheckBuffer(O) && !PyBytes_Check(O))
        fail(PyExc_TypeError, "'%U' got a %s; use device.array()", P.Name.get(),
             Py_TYPE(O)->tp_name);
      // The dictionary keeps the object, so its address stays its own.
      PyObject *Known;
      Ref Typed = Ref::take(
          PyTuple_Pack(2, reinterpret_cast<PyObject *>(Py_TYPE(O)), O));
      check(PyDict_SetDefaultRef(F.Constants, Typed, O, &Known));
      Id.insert(Id.end(),
                {int64_t(4) << 40, int64_t(reinterpret_cast<intptr_t>(Known))});
      Py_DECREF(Known);
    }
  }
  return Id;
}

/// Return \p F compiled for the arguments \p Args.
static const std::shared_ptr<Variant> &
findVariant(FunctionData &F, const std::vector<PyObject *> &Args) {
  Key Id = getKey(F, Args);
  auto At = F.Variants.find(Id);
  if (At == F.Variants.end())
    At = F.Variants.emplace(std::move(Id), compile(F, Args)).first;
  return At->second;
}

/// Leave only the arguments that each launch gets.
static void dropConstants(FunctionData &F, std::vector<PyObject *> &Args) {
  size_t Next = 0;
  for (size_t I = 0; I < Args.size(); ++I) {
    const Parameter &P = F.Params[std::min(I, F.Params.size() - 1)];
    if (Array::is(Args[I]) || P.Kind == Parameter::Number)
      Args[Next++] = Args[I];
  }
  Args.resize(Next);
}

static Ref callFunction(PyObject *Self, PyObject *const *Args, size_t Flags,
                        PyObject *Names) {
  FunctionData &F = FunctionBox::get(Self);
  parseSignature(F);
  std::vector<PyObject *> All =
      bindArguments(F, Args, size_t(PyVectorcall_NARGS(Flags)), Names);
  if (Trace::Current)
    return callInKernel(F, All);
  // A body may call its function again, so the variant has to stay.
  std::shared_ptr<Variant> V = findVariant(F, All);
  dropConstants(F, All);
  return V->launch(All.data(), All.size());
}

static Ref compileFunction(PyObject *Self, PyObject *const *Args,
                           Py_ssize_t Count, PyObject *Names) {
  FunctionData &F = FunctionBox::get(Self);
  parseSignature(F);
  return Compiled::create(
      findVariant(F, bindArguments(F, Args, size_t(Count), Names)));
}

static Ref clearFunction(PyObject *Self) {
  FunctionBox::get(Self).Variants.clear();
  PyDict_Clear(FunctionBox::get(Self).Constants);
  return none();
}

static Ref getAttributeOfBody(PyObject *Self, PyObject *Name) {
  if (PyObject *Own = PyObject_GenericGetAttr(Self, Name))
    return Ref::take(Own);
  if (!PyErr_ExceptionMatches(PyExc_AttributeError))
    throw Failure();
  PyErr_Clear();
  return Ref::take(PyObject_GetAttr(FunctionBox::get(Self).Body, Name));
}

static Ref getBody(PyObject *Self, void *) {
  return FunctionBox::get(Self).Body;
}

static Ref getFunctionText(PyObject *Self) {
  FunctionData &F = FunctionBox::get(Self);
  return Ref::take(PyUnicode_FromFormat(
      "<%s %U>", F.IsKernel ? "kernel" : "function", F.Name.get()));
}

template <bool IsKernel> static Ref decorate(PyObject *, PyObject *Body) {
  if (!PyCallable_Check(Body))
    fail(PyExc_TypeError, "%R is not a function", Body);
  FunctionData F;
  F.Body = Ref::share(Body);
  F.Name = getAttribute(Body, "__name__");
  F.IsKernel = IsKernel;
  F.Constants = Ref::take(PyDict_New());
  return FunctionBox::create(std::move(F));
}

//===----------------------------------------------------------------------===//
// Compiled forms
//===----------------------------------------------------------------------===//

static Ref callCompiled(PyObject *Self, PyObject *const *Args, size_t Flags,
                        PyObject *Names) {
  if (Names && PyTuple_GET_SIZE(Names))
    fail(PyExc_TypeError, "a compiled kernel takes no names");
  std::shared_ptr<Variant> V = Compiled::get(Self);
  return V->launch(Args, size_t(PyVectorcall_NARGS(Flags)));
}

/// What a saved kernel begins with.
struct Header {
  char Magic[8] = {'Y', 'O', 'T', 'H', 'O', 'N', '0', '1'};
  uint32_t NumIn = 0, NumOut = 0, ReturnsOne = 0, SlotSize = sizeof(Slot);
};
static_assert(std::is_trivially_copyable_v<Slot>);

static Ref save(PyObject *Self) {
  Variant &V = *Compiled::get(Self);
  if (!V.Captures.empty())
    fail(PyExc_ValueError, "the kernel uses an array that is no argument, "
                           "which cannot be saved");
  std::vector<char> Code = V.K.save();
  if (Code.empty())
    failWithLastError();
  Header H;
  H.NumIn = uint32_t(V.In.size());
  H.NumOut = uint32_t(V.Out.size());
  H.ReturnsOne = V.ReturnsOne;
  std::vector<Slot> Slots = V.In;
  Slots.insert(Slots.end(), V.Out.begin(), V.Out.end());
  std::string Bytes(reinterpret_cast<const char *>(&H), sizeof(H));
  Bytes.append(reinterpret_cast<const char *>(Slots.data()),
               Slots.size() * sizeof(Slot));
  Bytes.append(Code.data(), Code.size());
  return Ref::take(
      PyBytes_FromStringAndSize(Bytes.data(), Py_ssize_t(Bytes.size())));
}

Ref yothon::loadVariant(PyObject *Dev, yo::ListRef<char> Bytes) {
  Header H, Own;
  auto V = std::make_shared<Variant>();
  if (Bytes.size() >= sizeof(H))
    memcpy(&H, Bytes.data(), sizeof(H));
  size_t Count = size_t(H.NumIn) + H.NumOut;
  if (Bytes.size() < sizeof(H) || memcmp(H.Magic, Own.Magic, sizeof(H.Magic)) ||
      H.SlotSize != Own.SlotSize ||
      (Bytes.size() - sizeof(H)) / sizeof(Slot) < Count)
    fail(PyExc_ValueError, "these bytes are no saved kernel");
  std::vector<Slot> Slots(Count);
  if (Count)
    memcpy(static_cast<void *>(Slots.data()), Bytes.data() + sizeof(H),
           Count * sizeof(Slot));
  for (const Slot &S : Slots) {
    if (S.Dims.Rank > yo::MaxRank)
      fail(PyExc_ValueError, "these bytes are no saved kernel");
  }
  V->Dev = Ref::share(Dev);
  V->In.assign(Slots.begin(), Slots.begin() + H.NumIn);
  V->Out.assign(Slots.begin() + H.NumIn, Slots.end());
  V->ReturnsOne = H.ReturnsOne;
  size_t At = sizeof(H) + Count * sizeof(Slot);
  V->K = DeviceBox::get(Dev).Ctx->loadKernel(
      {Bytes.data() + At, Bytes.size() - At});
  if (!V->K)
    failWithLastError();
  return Compiled::create(std::move(V));
}

static Ref getCode(PyObject *Self, void *) {
  return Ref::take(
      PyUnicode_FromString(Compiled::get(Self)->K.getText().c_str()));
}
static Ref getSteps(PyObject *Self, void *) {
  return Ref::take(
      PyLong_FromUnsignedLong(Compiled::get(Self)->K.getNumSteps()));
}
static Ref getTempBytes(PyObject *Self, void *) {
  return Ref::take(PyLong_FromSize_t(Compiled::get(Self)->K.getTempSize()));
}

/// Create an object that Python calls with \p Call.
template <auto Call, typename BoxTy>
static Ref vectorcall(PyObject *Self, PyObject *Args, PyObject *Named) {
  Py_ssize_t Count = PyTuple_GET_SIZE(Args);
  std::vector<PyObject *> All(&PyTuple_GET_ITEM(Args, 0),
                              &PyTuple_GET_ITEM(Args, 0) + Count);
  Ref Names;
  if (Named && PyDict_GET_SIZE(Named)) {
    Ref Keys = Ref::take(PyDict_Keys(Named));
    Names = Ref::take(PyList_AsTuple(Keys));
    for (Py_ssize_t I = 0; I < PyTuple_GET_SIZE(Names.get()); ++I)
      All.push_back(PyDict_GetItem(Named, PyTuple_GET_ITEM(Names.get(), I)));
  }
  return Call(Self, All.data(), size_t(Count), Names);
}

void yothon::addFunction(PyObject *Module) {
  static PyGetSetDef FunctionProperties[] = {
      {"__wrapped__", Guarded<getBody>, nullptr, nullptr, nullptr}, {}};
  static PyMethodDef FunctionMethods[] = {
      method<compileFunction>("compile", "Compile for some arguments, and "
                                         "return this form."),
      method<clearFunction>("clear", "Forget all compiled forms."),
      {}};
  static PyType_Slot FunctionSlots[] = {
      {Py_tp_doc, const_cast<char *>("A kernel or a function in Python.")},
      {Py_tp_dealloc, reinterpret_cast<void *>(FunctionBox::free)},
      {Py_tp_repr, slot<getFunctionText>()},
      {Py_tp_call, slot<vectorcall<callFunction, FunctionBox>>()},
      {Py_tp_getattro, slot<getAttributeOfBody>()},
      {Py_tp_getset, FunctionProperties},
      {Py_tp_methods, FunctionMethods},
      {0, nullptr}};
  FunctionBox::define(Module, "yothon.Function", FunctionSlots);

  static PyGetSetDef CompiledProperties[] = {
      {"text", Guarded<getCode>, nullptr, "The kernel as MLIR.", nullptr},
      {"steps", Guarded<getSteps>, nullptr, "The number of steps.", nullptr},
      {"temp_bytes", Guarded<getTempBytes>, nullptr,
       "The bytes of temporary memory.", nullptr},
      {}};
  static PyMethodDef CompiledMethods[] = {
      method<save>("save", "Return the kernel as bytes for Device.load()."),
      {}};
  static PyType_Slot CompiledSlots[] = {
      {Py_tp_doc, const_cast<char *>("A function that is ready to run for some "
                                     "types, lengths and constants.")},
      {Py_tp_dealloc, reinterpret_cast<void *>(Compiled::free)},
      {Py_tp_call, slot<vectorcall<callCompiled, Compiled>>()},
      {Py_tp_getset, CompiledProperties},
      {Py_tp_methods, CompiledMethods},
      {0, nullptr}};
  Compiled::define(Module, "yothon.Compiled", CompiledSlots);

  static PyMethodDef Functions[] = {
      method<decorate<true>>("kernel", "Turn a function that stores into its "
                                       "arguments into a kernel."),
      method<decorate<false>>("func", "Turn a function that returns values "
                                      "into a compiled one."),
      {}};
  check(PyModule_AddFunctions(Module, Functions));
}
