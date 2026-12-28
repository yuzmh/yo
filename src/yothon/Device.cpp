//===- Device.cpp - Devices, and data from Python -------------------------===//
//
// Part of the Yo project, under the MIT License.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//

#include "Array.h"
#include <cstring>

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

Value yothon::fromData(PyObject *O, PyObject *Dev) {
  if (PyObject_CheckBuffer(O))
    return fromBuffer(O, Dev);
  // Lists are rare enough for Python, which returns a buffer.
  Ref Module = Ref::take(PyImport_ImportModule("yothon.arr"));
  return fromBuffer(
      Ref::take(PyObject_CallMethod(Module, "_read_list", "O", O)), Dev);
}

//===----------------------------------------------------------------------===//
// Devices
//===----------------------------------------------------------------------===//

static Device &getDevice(PyObject *O) { return DeviceBox::get(O); }

/// Open a device with a name, the most threads or 0, and whether to use the
/// cache on the disk.
static Ref open(PyObject *, PyObject *const *Args, Py_ssize_t Count) {
  auto [Name, Threads, UseCache] = take<3>(Args, Count);
  Ref Text = Ref::take(PyObject_Str(Name));
  std::string Id = PyUnicode_AsUTF8(Text);
  yo::ContextOptions Options = {unsigned(toSize(Threads)),
                                bool(PyObject_IsTrue(UseCache))};
  auto Ctx = yo::Context::create(Id.c_str(), Options);
  if (!Ctx)
    failWithLastError();
  return DeviceBox::create({std::move(Ctx), std::move(Id), {}});
}

static Ref countDevices(PyObject *, PyObject *Kind) {
  Ref Text = Ref::take(PyObject_Str(Kind));
  return Ref::take(
      PyLong_FromUnsignedLong(yo::getNumDevices(PyUnicode_AsUTF8(Text))));
}

static Ref getText(PyObject *Self) {
  return Ref::take(
      PyUnicode_FromFormat("<device %s: %s>", getDevice(Self).Name.c_str(),
                           getDevice(Self).Ctx->getDevice().Name.c_str()));
}

static Ref getDeviceName(PyObject *Self, void *) {
  return Ref::take(PyUnicode_FromString(getDevice(Self).Name.c_str()));
}

static Ref getIsGPU(PyObject *Self, void *) {
  return toBool(getDevice(Self).Ctx->getDevice().IsGPU);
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

/// Copy a buffer, or an array of another device.
static Ref copyArray(PyObject *Self, PyObject *O) {
  if (!Array::is(O))
    return wrap(fromData(O, Self));
  NodeRef From = toMemory(O);
  std::vector<char> Bytes(From->Memory->Data.getSize());
  if (!From->Memory->Data.read(Bytes.data()))
    failWithLastError();
  return wrap(upload(Self, From->Facts, Bytes.data()));
}

/// Use the memory of a buffer, or of an address with a shape and a type.
static Ref useMemory(PyObject *Self, PyObject *const *Args, Py_ssize_t Count) {
  auto [O, Dims, Ty] = take<3>(Args, Count);
  if (PyLong_Check(O))
    return wrap(wrapMemory(Self, {toType(Ty), toShape(Dims)},
                           PyLong_AsVoidPtr(O), nullptr));
  if (getDevice(Self).Ctx->getDevice().IsGPU)
    fail(PyExc_TypeError, "a GPU can only use an address of its memory");
  auto View = std::shared_ptr<Py_buffer>(new Py_buffer(), [](Py_buffer *V) {
    PyBuffer_Release(V);
    delete V;
  });
  check(PyObject_GetBuffer(O, View.get(), PyBUF_CONTIG | PyBUF_FORMAT));
  Info Facts = {getType(*View), {}};
  if (Facts.Ty == yo::Bool)
    fail(PyExc_TypeError, "Python has a byte for each Boolean, and Yo a bit");
  for (int I = 0; I < View->ndim; ++I)
    Facts.Dims.push(View->shape[I]);
  void *Memory = View->buf;
  return wrap(wrapMemory(Self, Facts, Memory, std::move(View)));
}

static Ref getQueue(PyObject *Self, void *) {
  return Ref::take(PyLong_FromVoidPtr(getDevice(Self).Ctx->getNativeQueue()));
}

static Ref isIdle(PyObject *Self, void *) {
  return toBool(getDevice(Self).Ctx->isIdle());
}

/// Return new memory with a shape and a type.
static Ref createArray(PyObject *Self, PyObject *const *Args,
                       Py_ssize_t Count) {
  auto [Dims, Ty] = take<2>(Args, Count);
  return wrap(allocate(Self, {toType(Ty), toShape(Dims)}));
}

/// Return an array of numbers, which belongs to no device yet, as one of this.
static Ref adopt(PyObject *Self, PyObject *O) {
  if (NodeRef &N = Array::get(O).V.Array; N && !N->Dev)
    N->Dev = Ref::share(Self);
  return Ref::share(O);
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
  return toBool(getDevice(Self).Ctx->supports(toType(Ty)));
}

void yothon::addDevice(PyObject *Module) {
  static PyGetSetDef Properties[] = {
      {"name", Guarded<getDeviceName>, nullptr, "The name, such as \"rocm:0\".",
       nullptr},
      {"is_gpu", Guarded<getIsGPU>, nullptr, "Whether it is a GPU.", nullptr},
      {"is_idle", Guarded<isIdle>, nullptr,
       "Whether all work is done, without waiting.", nullptr},
      {"queue", Guarded<getQueue>, nullptr,
       "The address of the hipStream_t of a GPU, or 0.", nullptr},
      {"info", Guarded<getInfo>, nullptr, "What is known about it.", nullptr},
      {}};
  static PyMethodDef Methods[] = {
      method<copyArray>("_copy"),
      method<createArray>("_empty"),
      method<useMemory>("_wrap"),
      method<adopt>("_adopt"),
      method<wait>("sync", "Wait until all work is done."),
      method<trim>("trim", "Give memory that is not used back."),
      method<supports>("supports", "Whether it computes with a type."),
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
      method<open>("_open"),
      method<countDevices>("device_count", "Return the number of devices of a "
                                           "kind, \"cpu\" or \"rocm\"."),
      {}};
  check(PyModule_AddFunctions(Module, Functions));
}
