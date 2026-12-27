/* The functions of HIP, the runtime of ROCm.
   SPDX-License-Identifier: MIT

   They are declared by hand, and looked up when the first GPU is opened.  So
   neither headers nor libraries of ROCm are needed to build YoPi.  The values
   are the same from HIP 6 on.  */

#ifndef YO_HIP_H
#define YO_HIP_H

#include <cstddef>
#include <string>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/DynamicLibrary.h"

namespace yo {

/* A queue of launches and copies, which run in order.  */
using HipStream = struct HipStreamRaw *;

/* A place in a stream that can be waited for.  */
using HipEvent = struct HipEventRaw *;

/* Loaded code, and a kernel of it.  */
using HipModule = struct HipModuleRaw *;
using HipFunction = struct HipFunctionRaw *;

/* Properties of a device that are numbers.  */
enum HipAttribute : int {
    HipSecondCache = 19, /* The bytes of the second cache.  */
    HipMostItems = 56,   /* The most work items of a group.  */
    HipWaveSize = 87     /* The work items that run in step.  */
};

/* An event that does not measure time.  */
constexpr unsigned hipplain = 2;

/* HIP, ready to be called.  The members have the names of the functions,
   without the prefix.  All functions return 0, or the code of an error.  */
struct Hip {
    int (*init)(unsigned flags);
    int (*getdevicecount)(int *count);
    int (*getdevice)(int *index);
    int (*setdevice)(int index);
    int (*getattribute)(int *value, int attribute, int index);
    int (*getproperties)(void *properties, int index);

    int (*malloc)(void **memory, size_t size);
    int (*free)(void *memory);
    int (*hostmalloc)(void **memory, size_t size, unsigned flags);
    int (*hostfree)(void *memory);

    int (*upload)(void *to, const void *from, size_t size, HipStream s);
    int (*download)(void *to, void *from, size_t size, HipStream s);
    int (*copy)(void *to, void *from, size_t size, HipStream s);

    int (*newstream)(HipStream *s, unsigned flags);
    int (*freestream)(HipStream s);
    int (*waitstream)(HipStream s);

    int (*newevent)(HipEvent *e, unsigned flags);
    int (*freeevent)(HipEvent e);
    int (*record)(HipEvent e, HipStream s);
    int (*waitevent)(HipEvent e);

    int (*loadmodule)(HipModule *m, const void *image);
    int (*freemodule)(HipModule m);
    int (*getfunction)(HipFunction *f, HipModule m, const char *name);
    int (*launch)(HipFunction f, unsigned groupsx, unsigned groupsy,
                  unsigned groupsz, unsigned itemsx, unsigned itemsy,
                  unsigned itemsz, unsigned shared, HipStream s, void **args,
                  void **extra);

    const char *(*errortext)(int code);

    /* The number of devices.  */
    int count;

    /* Return 0 if CODE is 0.  Otherwise, set the error that HIP cannot do
       WHAT, and return -1.  */
    int check(int code, const char *what) const;

    /* Set NAME to the name of the chip of device INDEX with its settings, such
       as "gfx1032" or "gfx90a:sramecc+:xnack-".  Return 0 or -1.  */
    int chipname(int index, std::string &name) const;
};

/* Return HIP, which is opened once, or NULL on errors.  */
const Hip *openhip();

/* A library of ROCm, which stays open until the process ends.  */
class Library {
public:
    /* Open the first one of NAMES that exists.  */
    explicit Library(llvm::ArrayRef<const char *> names);

    /* Set F to the function NAME.  */
    template <typename F> void find(F &f, const char *name)
    {
        f = reinterpret_cast<F>(address(name));
    }

    /* The first error, or an empty text.  */
    std::string error;

private:
    llvm::sys::DynamicLibrary library;

    bool open(const std::string &path);
    void *address(const char *name);
};

} // namespace yo

#endif /* YO_HIP_H */
