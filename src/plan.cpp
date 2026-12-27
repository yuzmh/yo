/* Programs as bytes, for the cache on disk.
   SPDX-License-Identifier: MIT  */

#include "plan.h"

#include <cstring>
#include <type_traits>

namespace yo {

namespace {

/* Appends numbers and lists to bytes.  */
struct Writer {
    std::vector<char> bytes;

    void raw(const void *from, size_t size)
    {
        auto *p = static_cast<const char *>(from);
        bytes.insert(bytes.end(), p, p + size);
    }

    void number(uint64_t v) { raw(&v, sizeof v); }

    template <typename T> void list(const T *from, size_t count)
    {
        static_assert(std::is_trivially_copyable_v<T>);
        number(count);
        raw(from, count * sizeof(T));
    }
};

/* Takes them again.  After the first problem, all results are empty.  */
struct Reader {
    llvm::ArrayRef<char> bytes;
    bool good = true;

    void raw(void *to, size_t size)
    {
        if (!good || size > bytes.size()) {
            good = false;
            return;
        }
        if (size)
            memcpy(to, bytes.data(), size);
        bytes = bytes.drop_front(size);
    }

    uint64_t number()
    {
        uint64_t v = 0;
        raw(&v, sizeof v);
        return good ? v : 0;
    }

    template <typename List> void list(List &to)
    {
        using T = typename List::value_type;
        uint64_t count = number();

        if (count > bytes.size() / sizeof(T)) {
            good = false;
            return;
        }
        to.resize(count);
        raw(to.data(), count * sizeof(T));
    }
};

/* Return whether all numbers of P point to something that exists.  */
bool isvalid(const Program &p, size_t depth = 0)
{
    size_t slots = p.slots.size();

    for (const Command &c : p.commands) {
        bool usespair = c.verb == Verb::Copy || c.verb == Verb::Swap;

        if (c.verb > Verb::Swap || (usespair && (c.a >= slots || c.b >= slots)))
            return false;
        if (c.verb == Verb::Step && c.a >= p.names.size())
            return false;
        if (c.verb == Verb::Loop)
            depth++;
        if (c.verb == Verb::End && !depth--)
            return false;

        for (uint32_t s : c.slots) {
            if (s >= slots)
                return false;
        }
        for (uint32_t l : c.loops) {
            if (l >= depth)
                return false;
        }
    }

    return depth == 0;
}

} // namespace

std::vector<char> pack(const Program &p)
{
    Writer w;

    w.number(p.arena);
    w.list(p.slots.data(), p.slots.size());

    w.number(p.commands.size());
    for (const Command &c : p.commands) {
        w.number(uint64_t(c.verb));
        w.number(c.a);
        w.number(c.b);
        w.number(c.size);
        w.raw(&c.extent, sizeof c.extent);
        w.list(c.slots.data(), c.slots.size());
        w.list(c.loops.data(), c.loops.size());
    }

    w.number(p.names.size());
    for (const std::string &name : p.names)
        w.list(name.data(), name.size());

    w.list(p.constants.data(), p.constants.size());
    w.list(p.object.data(), p.object.size());

    return std::move(w.bytes);
}

std::unique_ptr<Program> unpack(llvm::ArrayRef<char> bytes)
{
    auto p = std::make_unique<Program>();
    Reader r{bytes};

    p->arena = r.number();
    r.list(p->slots);

    for (uint64_t left = r.number(); left && r.good; left--) {
        Command c;
        c.verb = Verb(r.number());
        c.a = uint32_t(r.number());
        c.b = uint32_t(r.number());
        c.size = r.number();
        r.raw(&c.extent, sizeof c.extent);
        r.list(c.slots);
        r.list(c.loops);
        p->commands.push_back(std::move(c));
    }

    for (uint64_t left = r.number(); left && r.good; left--)
        r.list(p->names.emplace_back());

    r.list(p->constants);
    r.list(p->object);

    return r.good && r.bytes.empty() && isvalid(*p) ? std::move(p) : nullptr;
}

} // namespace yo
