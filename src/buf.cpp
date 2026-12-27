/* Physical memory.
   SPDX-License-Identifier: MIT  */

#include "core.h"
#include "err.h"

using namespace yo;

/* Return whether the numbers of a new buffer are valid.  */
static bool isshape(yo_dtype t, int rank, const int64_t *shape)
{
    if (rank < 0 || rank > YO_MAXRANK || (rank && !shape)) {
        yo_fail("a buffer has 0 to %d dimensions", YO_MAXRANK);
        return false;
    }

    if (!storebits(t)) {
        yo_fail("a buffer needs a valid type");
        return false;
    }

    for (int i = 0; i < rank; i++) {
        if (shape[i] < 1) {
            yo_fail("dimension %d of a buffer is less than 1", i);
            return false;
        }
    }

    return true;
}

yo_buf *yo_newbuf(yo_ctx *c, yo_dtype t, int rank, const int64_t *shape)
{
    if (!c) {
        yo_fail("yo_newbuf needs a context");
        return nullptr;
    }
    if (!isshape(t, rank, shape))
        return nullptr;

    auto b = std::make_unique<yo_buf>();
    b->ctx = c;
    b->type = t;
    b->shape.assign(shape, shape + rank);
    b->size = bytesof(t, b->shape);

    if (!b->size) {
        yo_fail("the buffer is too large");
        return nullptr;
    }

    b->memory = c->device->allocate(b->size);
    if (!b->memory) {
        yo_fail("there is no memory for a buffer of %zu bytes", b->size);
        return nullptr;
    }

    c->bufs.push_back(std::move(b));

    return c->bufs.back().get();
}

void yo_freebuf(yo_buf *b)
{
    if (!b)
        return;

    yo_ctx *c = b->ctx;
    c->device->release(b->memory, b->size);

    for (auto &x : c->bufs) {
        if (x.get() == b) {
            std::swap(x, c->bufs.back());
            c->bufs.pop_back();
            return;
        }
    }
}

int yo_write(yo_buf *b, const void *src)
{
    if (!b || !src)
        return yo_fail("yo_write needs a buffer and memory");

    return b->ctx->device->write(b->memory, src, b->size);
}

int yo_read(yo_buf *b, void *dst)
{
    if (!b || !dst)
        return yo_fail("yo_read needs a buffer and memory");

    return b->ctx->device->read(dst, b->memory, b->size);
}

size_t yo_size(const yo_buf *b)
{
    return b ? b->size : 0;
}

void *yo_ptr(yo_buf *b)
{
    return b && !b->ctx->device->target.isgpu ? b->memory : nullptr;
}
