/* The cache on disk.
   SPDX-License-Identifier: MIT  */

#include "test.h"

#include <dirent.h>
#include <limits.h>
#include <sys/stat.h>

/* The folder of a test, and the only file in it.  */
static char home[64], file[PATH_MAX];

/* Use a new folder for the cache.  */
static void enter(void)
{
    strcpy(home, "/tmp/yopi-cache.XXXXXX");

    if (!mkdtemp(home)) {
        perror("mkdtemp");
        exit(1);
    }

    setenv("YOPI_HOME", home, 1);
    unsetenv("YOPI_CACHE");
}

/* Return the number of files in the folder, and note the name of the last.  */
static int files(void)
{
    DIR *dir = opendir(home);
    struct dirent *item;
    int count = 0;

    while (dir && (item = readdir(dir))) {
        if (item->d_name[0] == '.')
            continue;
        snprintf(file, sizeof file, "%s/%s", home, item->d_name);
        count++;
    }

    if (dir)
        closedir(dir);

    return count;
}

/* Remove the folder.  */
static void leave(void)
{
    while (files())
        unlink(file);
    rmdir(home);
}

/* Compute 3 x + PLUS in a new context.  Return whether it is right.  */
static bool works(int32_t plus)
{
    enum { N = 9 };
    yo_ctx *c = yo_open(device);
    yo_kern *k = yo_newkern(c);
    yo_ten *x = yo_arg(k, YO_I32, YO_SHAPE(N));
    yo_buf *b = yo_newbuf(c, YO_I32, YO_SHAPE(N));
    int32_t a[N];
    bool good;

    for (int i = 0; i < N; i++)
        a[i] = i;
    yo_store(x, yo_add(yo_mul(x, yo_int(x, 3)), yo_int(x, plus)));

    good = b && !yo_write(b, a) && !yo_launch(k, b) && !yo_read(b, a);
    if (!good)
        printf("cannot run: %s\n", yo_error());
    for (int i = 0; i < N; i++)
        good = good && a[i] == 3 * i + plus;
    yo_close(c);

    return good;
}

/* Two contexts share a file, which is written once.  */
static void shared(void)
{
    struct stat first, second;

    enter();
    CHECK(works(1));
    CHECK(files() == 1);
    CHECK(!stat(file, &first));
    CHECK(works(1));
    CHECK(files() == 1);
    CHECK(!stat(file, &second));
    CHECK(first.st_ino == second.st_ino && first.st_size == second.st_size);

    /* A small difference makes another kernel.  */
    CHECK(works(2));
    CHECK(files() == 2);
    CHECK(works(1));
    leave();
}

/* Equal kernels of one context are compiled once, whatever came before.  */
static void again(void)
{
    enter();

    for (int i = 0; i < 3; i++) {
        yo_kern *k = yo_newkern(ctx);
        yo_ten *x = yo_arg(k, YO_F32, YO_SHAPE(5));

        yo_store(x, yo_neg(x));
        CHECK(!yo_compile(k));
    }

    CHECK(files() == 1);
    leave();
}

/* Read the file into P, or write it from there.  */
static void transfer(char *p, size_t size, bool iswrite)
{
    FILE *f = fopen(file, iswrite ? "wb" : "rb");

    CHECK(f &&
          size == (iswrite ? fwrite(p, 1, size, f) : fread(p, 1, size, f)));
    if (f)
        fclose(f);
}

/* A file with any damage is as good as none, and is replaced.  */
static void damaged(void)
{
    struct stat info;
    size_t size;
    char *p, *q;

    enter();
    CHECK(works(1));
    CHECK(files() == 1 && !stat(file, &info));
    size = (size_t)info.st_size;
    p = mem(size + 9);
    q = mem(size + 9);
    transfer(p, size, false);

    for (int i = 0; i < 24; i++) {
        size_t now = i < 4 ? size * (size_t)i / 4 : i == 4 ? size + 9 : size;

        memcpy(q, p, size);
        if (i > 4 && i < 14)
            q[i * 3 - 15] ^= 0x10;
        if (i >= 14)
            q[rnd() % size] ^= 1;
        transfer(q, now, true);

        if (!CHECK(works(1)) || !CHECK(files() == 1) ||
            !CHECK(!stat(file, &info) && (size_t)info.st_size == size))
            printf("  damage %d\n", i);
    }

    leave();
}

static void off(void)
{
    enter();
    setenv("YOPI_CACHE", "0", 1);
    CHECK(works(1));
    CHECK(works(1));
    CHECK(files() == 0);
    leave();
}

/* The cache is not necessary: the folder may be missing or closed.  */
static void unusable(void)
{
    enter();
    setenv("YOPI_HOME", "/dev/null/none", 1);
    CHECK(works(1));

    setenv("YOPI_HOME", home, 1);
    CHECK(!chmod(home, 0500));
    CHECK(works(1));

    /* What others can write is not safe to run.  */
    CHECK(!chmod(home, 0777));
    CHECK(works(1));
    CHECK(files() == 0);
    CHECK(!chmod(home, 0700));
    leave();
}

/* Several processes fill the cache at once.  */
static void parallel(void)
{
    if (isgpu()) {
        skip("processes that are copies of one with an open GPU");
        return;
    }

    enter();

    for (int i = 0; i < 4; i++) {
        pid_t child = fork();

        CHECK(child >= 0);
        if (!child)
            _exit(!works(1) || !works(2));
    }

    for (int i = 0; i < 4; i++) {
        int status;

        CHECK(wait(&status) > 0 && status == 0);
    }

    CHECK(files() == 2);
    leave();
}

MAIN(TEST(shared), TEST(again), TEST(damaged), TEST(off), TEST(unusable),
     TEST(parallel))
