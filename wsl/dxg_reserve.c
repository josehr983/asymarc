/* SPDX-License-Identifier: MIT */
/*
 * Works around https://github.com/intel/compute-runtime/issues/1032 on WSL2 PCs with three or more GPUs (the
 * integrated one counts).
 *
 * To reserve GPU addresses, Intel's driver names the GPU by its paging queue: an obsolete field that shares its place
 * with the adapter. Both kinds of handles are small numbers, and with three GPUs the first paging queue has the same
 * number as the third adapter: the request fails, or lands on the wrong card. This library, loaded before the driver,
 * remembers the adapter of every paging queue and puts the adapter in the request, as Microsoft's interface asks.
 *
 *   NEOReadDebugKeys=1 DisableDeepBind=1 LD_PRELOAD=dxg_reserve.so program        DXG_RESERVE_LOG=1 shows what it changes
 */
#define _GNU_SOURCE
#include <linux/ioctl.h>
#include <linux/types.h>
#include "d3dkmthk.h"
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#define SLOTS 1024 /* of each map, a ring: the newest entry of a handle wins */
struct map { __u32 key[SLOTS], value[SLOTS]; unsigned n; };

static struct map device_adapter, queue_adapter;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int (*real_ioctl)(int, unsigned long, ...);

static void put(struct map *m, __u32 key, __u32 value) {
  m->key[m->n % SLOTS] = key;
  m->value[m->n++ % SLOTS] = value;
}
static __u32 get(const struct map *m, __u32 key) {
  for (unsigned i = 1; i <= SLOTS && i <= m->n; i++)
    if (m->key[(m->n - i) % SLOTS] == key) return m->value[(m->n - i) % SLOTS];
  return 0;
}
__attribute__((constructor)) static void find_real(void) { real_ioctl = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl"); }

static int reserve(int fd, unsigned long cmd, struct d3dddi_reservegpuvirtualaddress *r) {
  const __u32 sent = r->adapter.v;
  pthread_mutex_lock(&lock);
  const __u32 adapter = get(&queue_adapter, sent);
  pthread_mutex_unlock(&lock);
  if (adapter) r->adapter.v = adapter;
  const int result = real_ioctl(fd, cmd, r), error = errno;
  if (adapter) {
    r->adapter.v = sent; /* the caller finds its structure as it left it */
    if (getenv("DXG_RESERVE_LOG")) fprintf(stderr, "[dxg_reserve] queue %x -> adapter %x, %.2f MiB: %s\n", sent, adapter, r->size / 1048576., result ? "failed" : "ok");
  }
  errno = error;
  return result;
}

int ioctl(int fd, unsigned long cmd, ...) {
  va_list args;
  va_start(args, cmd);
  void *arg = va_arg(args, void *);
  va_end(args);
  if (!real_ioctl) find_real();
  if (cmd == LX_DXRESERVEGPUVIRTUALADDRESS) return reserve(fd, cmd, arg);
  const int result = real_ioctl(fd, cmd, arg), error = errno;
  if (!result && (cmd == LX_DXCREATEDEVICE || cmd == LX_DXCREATEPAGINGQUEUE)) {
    pthread_mutex_lock(&lock);
    if (cmd == LX_DXCREATEDEVICE) {
      const struct d3dkmt_createdevice *c = arg;
      put(&device_adapter, c->device.v, c->adapter.v);
    } else {
      const struct d3dkmt_createpagingqueue *c = arg;
      put(&queue_adapter, c->paging_queue.v, get(&device_adapter, c->device.v));
    }
    pthread_mutex_unlock(&lock);
  }
  errno = error;
  return result;
}
