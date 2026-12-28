//===- Device.cpp - Devices, and data from Python -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include "Function.h"
#include "Trace.h"
#include <cstring>
#include <map>

using namespace yothon;

//===----------------------------------------------------------------------===//
// Data
//===----------------------------------------------------------------------===//

/// Return the array with \p Facts and the elements \p Bytes.
static Value create(PyObject *Dev, const Info &Facts, const void *Bytes) {
  if (Trace *T = Trace::Current) {
    Tensor C = T->getKernel().createConstant(Facts.Ty, Facts.Dims, Bytes);
    if (!C)
      failWithLastError();
    return Value(C);
  }
  if (!Dev)
    fail(PyExc_ValueError, "no operand tells the device; use device.array()");
  return upload(Dev, Facts, Bytes);
}

/// Return the type of the elements of \p View.
static ElementType getType(const Py_buffer &View) {
  const char *Format = View.format ? View.format : "B";
  if (strchr("@=<", *Format))
    ++Format;
  unsigned Bits = unsigned(View.itemsize) * 8;
  if (*Format && !Format[1]) {
    if (*Format == '?')
      return yo::Bool;
    if (strchr("bhilqn", *Format))
      return yo::getSigned(Bits);
    if (strchr("BHILQN", *Format))
      return yo::getUnsigned(Bits);
    if (strchr("efd", *Format))
      return ElementType(ElementType::IEEE, Bits);
  }
  fail(PyExc_TypeError, "a buffer with the format '%s' is no array", Format);
}

static Value fromBuffer(PyObject *O, PyObject *Dev) {
  struct Guard {
    Py_buffer View = {};
    ~Guard() { PyBuffer_Release(&View); }
  } G;
  check(PyObject_GetBuffer(O, &G.View, PyBUF_FULL_RO));
  Info Facts = {getType(G.View), {}};
  for (int I = 0; I < G.View.ndim; ++I)
    Facts.Dims.push(G.View.shape[I]);

  std::vector<char> Copy;
  const void *Bytes = G.View.buf;
  if (!PyBuffer_IsContiguous(&G.View, 'C')) {
    Copy.resize(size_t(G.View.len));
    check(PyBuffer_ToContiguous(Copy.data(), &G.View, G.View.len, 'C'));
    Bytes = Copy.data();
  }
  if (Facts.Ty != yo::Bool)
    return create(Dev, Facts, Bytes);

  // Python has a byte for each Boolean.
  auto *From = static_cast<const char *>(Bytes);
  std::vector<char> Bits(size_t(G.View.len + 7) / 8);
  for (size_t I = 0; I < size_t(G.View.len); ++I)
    Bits[I / 8] = char(Bits[I / 8] | (From[I] != 0) << I % 8);
  return create(Dev, Facts, Bits.data());
}

static bool isList(PyObject *O) { return PyList_Check(O) || PyTuple_Check(O); }

/// Add the numbers of the nested list \p O to \p Out. The axis \p Axis is that
/// of its elements.
static void flatten(PyObject *O, unsigned Axis, Shape &Dims,
                    std::vector<PyObject *> &Out) {
  if (!isList(O)) {
    if (!isNumber(O))
      fail(PyExc_TypeError, "%R is not a number", O);
    if (Axis != Dims.Rank)
      fail(PyExc_ValueError, "the lists have different depths");
    return Out.push_back(O);
  }
  Py_ssize_t Count = PySequence_Fast_GET_SIZE(O);
  if (Axis == Dims.Rank && Out.empty())
    Dims.push(Count);
  if (Axis >= Dims.Rank || Dims[Axis] != Count)
    fail(PyExc_ValueError, "the lists have different lengths or depths");
  for (Py_ssize_t I = 0; I < Count; ++I)
    flatten(PySequence_Fast_GET_ITEM(O, I), Axis + 1, Dims, Out);
}

static Value fromList(PyObject *O, PyObject *Dev) {
  Info Facts;
  std::vector<PyObject *> All;
  flatten(O, 0, Facts.Dims, All);
  if (All.empty())
    fail(PyExc_ValueError, "an array has at least one element");
  bool HasFloat = false, HasInteger = false, IsLong = false;
  for (PyObject *X : All) {
    ElementType Ty = getNumberType(X);
    HasFloat |= Ty.isFloat();
    HasInteger |= Ty.isInteger() && Ty != yo::Bool;
    IsLong |= Ty == yo::I64;
  }
  // These have all numbers of the types that a list without a type gets.
  if (HasFloat) {
    std::vector<float> Reals;
    for (PyObject *X : All)
      Reals.push_back(float(PyFloat_AsDouble(X)));
    Facts.Ty = yo::F32;
    return create(Dev, Facts, Reals.data());
  }
  std::vector<int64_t> Integers;
  for (PyObject *X : All)
    Integers.push_back(int64_t(PyLong_AsUnsignedLongLongMask(X)));
  Facts.Ty = yo::I64;
  Value V = create(Dev, Facts, Integers.data());
  return cast(V, IsLong ? yo::I64 : HasInteger ? yo::I32 : yo::Bool);
}

Value yothon::fromData(PyObject *O, PyObject *Dev) {
  if (PyObject_CheckBuffer(O))
    return fromBuffer(O, Dev);
  if (isList(O))
    return fromList(O, Dev);
  fail(PyExc_TypeError, "%s is no array, number, buffer or list",
       Py_TYPE(O)->tp_name);
}

//===----------------------------------------------------------------------===//
// Devices
//===----------------------------------------------------------------------===//

static Device &getDevice(PyObject *O) { return DeviceBox::get(O); }

/// Return the type \p O, or \p Default for None.
static ElementType toType(PyObject *O, ElementType Default) {
  return O == Py_None ? Default : toType(O);
}

static Ref openDevice(PyObject *, PyObject *const *Args, Py_ssize_t Count,
                      PyObject *Names) {
  static constexpr const char *Known[] = {"name", "threads", "cache"};
  PyObject *All[] = {nullptr, nullptr, Py_True};
  parseArguments("device", Known, 0, Args, Count, Names, All);
  const char *Name = All[0] ? PyUnicode_AsUTF8(All[0]) : "cpu";
  if (!Name)
    throw Failure();
  yo::ContextOptions Options;
  if (All[1])
    Options.NumThreads = unsigned(toSize(All[1]));
  Options.UseDiskCache = check(PyObject_IsTrue(All[2]));

  // The same device is opened once. It stays open, like the kernels for it.
  static auto &Open = *new std::map<std::string, Ref>;
  std::string Id = strcmp(Name, "rocm") ? Name : "rocm:0";
  std::string FullId = Id + "/" + std::to_string(Options.NumThreads) +
                       (Options.UseDiskCache ? "/1" : "/0");
  Ref &Dev = Open[FullId];
  if (!Dev) {
    auto Ctx = yo::Context::create(Name, Options);
    if (!Ctx)
      failWithLastError();
    Dev = DeviceBox::create({std::move(Ctx), Id, {}});
  }
  return Dev;
}

static Ref countDevices(PyObject *, PyObject *Kind) {
  const char *Name = PyUnicode_AsUTF8(Kind);
  if (!Name)
    throw Failure();
  return Ref::take(PyLong_FromUnsignedLong(yo::getNumDevices(Name)));
}

static Ref getText(PyObject *Self) {
  return Ref::take(
      PyUnicode_FromFormat("<device %s: %s>", getDevice(Self).Name.c_str(),
                           getDevice(Self).Ctx->getDevice().Name.c_str()));
}

static Ref getDeviceName(PyObject *Self, void *) {
  return Ref::take(PyUnicode_FromString(getDevice(Self).Name.c_str()));
}

/// Return what is known about the device as a dictionary.
static Ref getInfo(PyObject *Self, void *) {
  yo::DeviceInfo D = getDevice(Self).Ctx->getDevice();
  return Ref::take(Py_BuildValue(
      "{s:s,s:s,s:O,s:I,s:I,s:n,s:n,s:n,s:n}", "name", D.Name.c_str(), "chip",
      D.Chip.c_str(), "is_gpu", D.IsGPU ? Py_True : Py_False, "cores",
      D.NumCores, "vector_bits", D.VectorBits, "l1_bytes",
      Py_ssize_t(D.L1Bytes), "l2_bytes", Py_ssize_t(D.L2Bytes), "l3_bytes",
      Py_ssize_t(D.L3Bytes), "memory_bytes", Py_ssize_t(D.MemoryBytes)));
}

static Ref createArray(PyObject *Self, PyObject *const *Args, Py_ssize_t Count,
                       PyObject *Names) {
  static constexpr const char *Known[] = {"data", "dtype"};
  PyObject *All[] = {nullptr, Py_None};
  parseArguments("array", Known, 1, Args, Count, Names, All);
  Value V;
  if (Array::is(All[0])) {
    NodeRef &From = toMemory(All[0]);
    if (From->Dev == Self) {
      V = From;
    } else {
      std::vector<char> Bytes(From->Memory->Data.getSize());
      if (!From->Memory->Data.read(Bytes.data()))
        failWithLastError();
      V = upload(Self, From->Facts, Bytes.data());
    }
  } else if (isNumber(All[0])) {
    V = createNumber(All[0], toType(All[1], getNumberType(All[0])));
    V.Array->Dev = Ref::share(Self);
  } else {
    V = fromData(All[0], Self);
  }
  return wrap(cast(V, toType(All[1], V.getInfo().Ty)));
}

static Ref createEmpty(PyObject *Self, PyObject *const *Args, Py_ssize_t Count,
                       PyObject *Names) {
  static constexpr const char *Known[] = {"shape", "dtype"};
  PyObject *All[] = {nullptr, Py_None};
  parseArguments("empty", Known, 1, Args, Count, Names, All);
  return wrap(allocate(Self, {toType(All[1], yo::F32), toShape(All[0])}));
}

static Ref createFull(PyObject *Self, PyObject *const *Args, Py_ssize_t Count,
                      PyObject *Names) {
  static constexpr const char *Known[] = {"shape", "value", "dtype"};
  PyObject *All[] = {nullptr, nullptr, Py_None};
  parseArguments("full", Known, 2, Args, Count, Names, All);
  if (!isNumber(All[1]))
    fail(PyExc_TypeError, "%R is not a number", All[1]);
  Value V = createNumber(All[1], toType(All[2], getNumberType(All[1])));
  V.Array->Dev = Ref::share(Self);
  Shape Dims = toShape(All[0]);
  for (int64_t N : Dims) {
    if (N < 1)
      fail(PyExc_ValueError, "an array has at least one element");
  }
  return wrap(apply({OpKind::Broadcast, 0, {Dims.begin(), Dims.end()}}, {V}));
}

static Ref wait(PyObject *Self) {
  if (!getDevice(Self).Ctx->wait())
    failWithLastError();
  return none();
}

static Ref trim(PyObject *Self) {
  getDevice(Self).Ctx->trim();
  return none();
}

static Ref supports(PyObject *Self, PyObject *Ty) {
  bool Can = getDevice(Self).Ctx->supports(toType(Ty));
  return Ref::share(Can ? Py_True : Py_False);
}

static Ref load(PyObject *Self, PyObject *Bytes) {
  char *Data;
  Py_ssize_t Size;
  check(PyBytes_AsStringAndSize(Bytes, &Data, &Size));
  return loadVariant(Self, {Data, size_t(Size)});
}

void yothon::addDevice(PyObject *Module) {
  static PyGetSetDef Properties[] = {
      {"name", Guarded<getDeviceName>, nullptr, "The name, such as \"rocm:0\".",
       nullptr},
      {"info", Guarded<getInfo>, nullptr, "What is known about it.", nullptr},
      {}};
  static PyMethodDef Methods[] = {
      method<createArray>("array", "Copy numbers, lists or a buffer."),
      method<createEmpty>("empty", "Return memory with any contents."),
      method<createFull>("full", "Return an array of one number."),
      method<wait>("sync", "Wait until all work is done."),
      method<trim>("trim", "Give memory that is not used back."),
      method<supports>("supports", "Whether it computes with a type."),
      method<load>("load", "Return the kernel that save() wrote to bytes. "
                           "They contain code, so only load your own."),
      {}};
  static PyType_Slot Slots[] = {
      {Py_tp_doc, const_cast<char *>("A device that has arrays and runs "
                                     "kernels.")},
      {Py_tp_dealloc, reinterpret_cast<void *>(DeviceBox::free)},
      {Py_tp_repr, slot<getText>()},
      {Py_tp_getset, Properties},
      {Py_tp_methods, Methods},
      {0, nullptr}};
  DeviceBox::define(Module, "yothon.Device", Slots);
  static PyMethodDef Functions[] = {
      method<openDevice>("device", "Open \"cpu\", or \"rocm:N\" for a GPU."),
      method<countDevices>("device_count", "Return the number of devices of a "
                                           "kind, \"cpu\" or \"rocm\"."),
      {}};
  check(PyModule_AddFunctions(Module, Functions));
}
