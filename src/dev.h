/* Devices: memory, and launches of compiled steps.
   SPDX-License-Identifier: MIT  */

#ifndef YO_DEV_H
#define YO_DEV_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

namespace yo {

/* What the compiler has to know about a device.  */
struct Target {
    bool isgpu;

    std::string triple;
    std::string cpu;
    std::string features;

    /* The width of a vector in bits, and the number of vector registers.  */
    unsigned vectorbits;
    unsigned registers;

    /* Whether kernels can call the functions of libmvec, which are those of the
       C library for vectors.  */
    bool vectormath;

    /* The bytes of the first two caches of a core.  */
    size_t cache1;
    size_t cache2;

    /* The cores that share the work of a step.  */
    unsigned cores;
};

/* The shape of a launch.  A step has UNITS units of work, and unit UNITS - 1
   may be smaller than the others.  WORK is about how many nanoseconds all of
   them take on one thread.  */
struct Extent {
    int64_t units;
    int64_t work;
};

/* Loaded machine code.  */
struct Code {
    virtual ~Code() = default;
};

struct Device {
    Target target;

    virtual ~Device() = default;

    /* Return SIZE bytes of memory, aligned to 64 bytes, or NULL.  */
    virtual void *allocate(size_t size) = 0;
    virtual void release(void *memory, size_t size) = 0;

    /* Copy between the host and the device, or within the device.  Copies and
       launches take effect in their order.  Return 0 or -1.  */
    virtual int write(void *to, const void *from, size_t size) = 0;
    virtual int read(void *to, const void *from, size_t size) = 0;
    virtual int copy(void *to, const void *from, size_t size) = 0;

    /* Wait for all work.  Return 0, or -1 if some of it failed.  */
    virtual int wait() = 0;

    /* Load the object file OBJECT with the functions NAMES.  Return NULL on
       errors.  */
    virtual std::unique_ptr<Code> load(llvm::ArrayRef<char> object,
                                       llvm::ArrayRef<std::string> names) = 0;

    /* Run function number STEP of CODE with the pointers and numbers.  */
    virtual int run(Code &code, unsigned step, llvm::ArrayRef<void *> pointers,
                    llvm::ArrayRef<int64_t> scalars, Extent extent) = 0;
};

/* Open the processor, or GPU number INDEX.  Return NULL on errors.  */
std::unique_ptr<Device> opencpu();
std::unique_ptr<Device> openrocm(int index);

} // namespace yo

#endif /* YO_DEV_H */
