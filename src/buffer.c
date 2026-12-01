#include "activation_store.h"

static void free_buffer(void *allocation, size_t bytes) {
    (void)bytes;
    free(allocation);
}

size_t tensor_memory_unlimited(void) {
    return (uintmax_t)SIZE_MAX > INT64_MAX ? (size_t)INT64_MAX : SIZE_MAX;
}

size_t tensor_memory_available(VM *v) {
    TensorMemory *m = &v->tensor_memory;
    return m->limit - m->heap - m->reserved;
}

static void update_peak(TensorMemory *m) {
    size_t total = m->heap + m->reserved + m->cached;
    if (total > m->peak)
        m->peak = total;
}

size_t tensor_pool_trim(VM *v) {
    TensorMemory *m = &v->tensor_memory;
    size_t bytes = m->cached;
    free(m->pool);
    m->pool = NULL;
    m->cached = 0;
    return bytes;
}

unsigned char *tensor_workspace_acquire(VM *v, size_t bytes) {
    TensorMemory *m = &v->tensor_memory;
    if (m->reserved || !bytes || bytes > tensor_memory_available(v))
        return NULL;
    unsigned char *memory;
    if (m->cached == bytes) {
        memory = m->pool;
        m->pool = NULL;
        m->cached = 0;
    } else {
        tensor_pool_trim(v);
        memory = malloc(bytes);
        if (!memory)
            return NULL;
    }
    m->reserved = bytes;
    update_peak(m);
    return memory;
}

void tensor_workspace_release(VM *v, unsigned char *memory) {
    TensorMemory *m = &v->tensor_memory;
    size_t bytes = m->reserved;
    m->reserved = 0;
    if (bytes <= 8u * 1024 * 1024) {
        m->pool = memory;
        m->cached = bytes;
    } else
        free(memory);
}

void tensor_buffer_release(VM *v, Buffer *buffer) {
    if (!buffer->release && !buffer->release_external)
        return;
    TensorMemory *m = &v->tensor_memory;
    if (buffer->mapped)
        m->mapped -= buffer->allocation_bytes;
    else
        m->heap -= buffer->bytes;
    if (buffer->release_external)
        buffer->release_external(buffer->external_context);
    else
        buffer->release(buffer->allocation, buffer->allocation_bytes);
    offload_file_release(buffer);
    buffer->release = NULL;
    buffer->release_external = NULL;
}

/* The caller owns a private heap buffer that no live tensor will read again. */
void tensor_buffer_discard(VM *v, Obj *object) {
    Buffer *buffer = &object->as.buffer;
    account(v, object, buffer->bytes, 0);
    tensor_buffer_release(v, buffer);
}

void tensor_bump_version(VM *v, Obj *buffer) {
    if (buffer->as.buffer.version == UINT64_MAX)
        vmerror_kind(v, "mutation", "tensor buffer version exhausted");
    buffer->as.buffer.version++;
}

static void check_capacity(VM *v, size_t bytes) {
    if (bytes > PTRDIFF_MAX)
        vmerror(v, "tensor buffer exceeds addressable size");
    if (bytes > tensor_memory_available(v))
        vmerror_kind(v, "memory_budget", "tensor memory budget exceeded");
}

/* Admission already covers the live heap and active workspace. Release
 * an idle workspace before the admitted payload can become live. */
void tensor_heap_prepare(VM *v, size_t admitted_bytes) {
    if (v->tensor_memory.cached > tensor_memory_available(v) - admitted_bytes)
        tensor_pool_trim(v);
}

static void charge_heap(VM *v, size_t bytes) {
    TensorMemory *m = &v->tensor_memory;
    m->heap += bytes;
    update_peak(m);
}

void buffer_init_owned(VM *v, Obj *buffer, void *data, size_t bytes) {
    buffer->as.buffer = (Buffer){.data = data,
                                 .allocation = data,
                                 .bytes = bytes,
                                 .allocation_bytes = bytes,
                                 .alignment = _Alignof(max_align_t),
                                 .release = free_buffer};
    account(v, buffer, 0, bytes);
    charge_heap(v, bytes);
}

void buffer_init_borrowed(VM *v, Obj *buffer, const void *data, size_t bytes,
                          void (*release)(void *), void *context) {
    buffer->as.buffer = (Buffer){.data = (unsigned char *)data,
                                 .bytes = bytes,
                                 .alignment = 1,
                                 .readonly = true,
                                 .release_external = release,
                                 .external_context = context};
    charge_heap(v, bytes);
}

Obj *buffer_new(VM *v, size_t bytes) {
    check_capacity(v, bytes);
    Obj *buffer = newobj(v, O_BUFFER);
    tensor_heap_prepare(v, bytes);
    buffer_init_owned(v, buffer, mem(bytes), bytes);
    return buffer;
}

/* These calls are synchronous and do not invoke user code. No native
 * buffer created after the checkpoint can escape an exception. */
void discard_unpublished_buffers(VM *v, Obj *checkpoint) {
    for (Obj *o = v->objects; o != checkpoint; o = o->next)
        if (o->type == O_BUFFER && o->as.buffer.release && !o->as.buffer.mapped)
            tensor_buffer_discard(v, o);
}

void native_buffer_unwind(VM *v) {
    if (v->native_buffer_checkpoint) {
        discard_unpublished_buffers(v, v->native_buffer_checkpoint);
        v->native_buffer_checkpoint = NULL;
    }
}
