#include "nn.h"

enum {
    FEATURES,
    SAME_SHAPE,
    ROW_MAX,
    RELU,
    PATCHES,
    BIAS,
    CLASS_VALUES,
    ACCURACY,
    DATASET_SIZE,
    SGD,
    ADAM,
    ADAMW,
    SAVE,
    LOAD,
    FINITE
};

static const char *const names[] = {
    "features",     "same_shape", "row_max", "relu",  "patches", "bias", "class_values", "accuracy",
    "dataset_size", "sgd",        "adam",    "adamw", "save",    "load", "finite"};

Obj *nn_module(VM *v) {
    return named_native_module(v, "_nn", names, sizeof names / sizeof *names, NN_BASE);
}

TypedTensor nn_tensor(VM *v, Val value) {
    value = ad_primal(value);
    if (!isobj(value, O_TYPED_TENSOR) && !isobj(value, O_ARRAY))
        vmerror_kind(v, "type", "nn expects a dense Float64 tensor");
    TypedTensor t = typed_tensor(v, value);
    if (t.dtype != DT_F64)
        vmerror_kind(v, "dtype", "nn expects Float64 tensor values");
    return t;
}

static double item(const TypedTensor *t, size_t i) {
    double value;
    memcpy(&value, typed_element(t, typed_offset(t, i)), sizeof value);
    return value;
}

static TypedTensor matrix(VM *v, Val value) {
    TypedTensor t = nn_tensor(v, value);
    if (t.rank != 2 || !t.n)
        vmerror_kind(v, "shape", "nn operation requires a nonempty rank-two tensor");
    return t;
}

static void same_shape(VM *v, const TypedTensor *a, const TypedTensor *b) {
    if (!a->n || a->rank != b->rank || memcmp(a->shape, b->shape, a->rank * sizeof(int)))
        vmerror_kind(v, "shape", "nn requires matching nonempty tensor shapes");
}

static int positive_int(VM *v, Val x, bool allow_zero) {
    if (x.t != V_INT || x.i < (allow_zero ? 0 : 1) || x.i > INT_MAX)
        vmerror_kind(v, "domain", "invalid nn size, stride or padding");
    return (int)x.i;
}

static void bias(VM *v, Val input, Val requested) {
    if (requested.t == V_NIL)
        return;
    TypedTensor a = nn_tensor(v, input), b = nn_tensor(v, requested);
    if (b.rank != 1 || b.shape[0] != a.shape[a.rank - 1])
        vmerror_kind(v, "shape", "nn bias/scale must match the last output axis");
}

/* Flatten [batch, out_h, out_w, kh, kw, channel] into an im2col matrix.
 * Indices for padding have no source and therefore no AD edge. */
bool nn_patch_source(const TypedTensor *x, const int *axes, size_t index, size_t *source) {
    int kh = axes[0], kw = axes[1], stride = axes[2], pad = axes[3];
    int oh = axes[4], ow = axes[5], channels = x->shape[3];
    size_t channel = index % channels;
    index /= channels;
    size_t kernel_x = index % kw;
    index /= kw;
    size_t kernel_y = index % kh;
    index /= kh;
    int64_t input_x = (int64_t)(index % ow) * stride + (int64_t)kernel_x - pad;
    index /= ow;
    int64_t input_y = (int64_t)(index % oh) * stride + (int64_t)kernel_y - pad;
    if (input_x < 0 || input_y < 0 || input_x >= x->shape[2] || input_y >= x->shape[1])
        return false;
    *source =
        ((index / oh * (size_t)x->shape[1] + (size_t)input_y) * x->shape[2] + (size_t)input_x) *
            channels +
        channel;
    return true;
}

static int patch_extent(VM *v, int input, int kernel, int stride, int pad) {
    int64_t padded = (int64_t)input + 2 * (int64_t)pad - kernel;
    if (padded < 0 || padded / stride + 1 > ARDA_MAX_ELEMENTS)
        vmerror_kind(v, "shape", "invalid nn convolution output extent");
    return (int)(padded / stride + 1);
}

static int patch_product(VM *v, int a, int b, int c) {
    if ((uint64_t)a > ARDA_MAX_ELEMENTS / (uint64_t)b ||
        (uint64_t)a * b > ARDA_MAX_ELEMENTS / (uint64_t)c)
        vmerror_kind(v, "shape", "nn convolution patch matrix exceeds the tensor element limit");
    return (int)(a * b * c);
}

static Val patches(VM *v, Val *args) {
    TypedTensor x = nn_tensor(v, args[0]);
    if (x.rank != 4 || !x.n)
        vmerror_kind(v, "shape", "nn conv2d requires nonempty NHWC input");
    int kh = positive_int(v, args[1], false), kw = positive_int(v, args[2], false);
    int stride = positive_int(v, args[3], false), pad = positive_int(v, args[4], true);
    int h = patch_extent(v, x.shape[1], kh, stride, pad);
    int w = patch_extent(v, x.shape[2], kw, stride, pad);
    int rows = patch_product(v, x.shape[0], h, w), columns = patch_product(v, kh, kw, x.shape[3]);
    int shape[] = {rows, columns}, axes[8] = {kh, kw, stride, pad, h, w};
    Obj *out = typed_new(v, DT_F64, 2, shape);
    double *dst = (double *)typed_element(&out->as.tensor, 0);
    bool packed = typed_contiguous(&x);
    for (size_t i = 0; i < out->as.tensor.n; i++) {
        size_t source;
        if (nn_patch_source(&x, axes, i, &source)) {
            ptrdiff_t at = packed ? (ptrdiff_t)(x.offset + source) : typed_offset(&x, source);
            memcpy(dst + i, typed_element(&x, at), sizeof(double));
        }
    }
    Val result = objval(out);
    if (isobj(args[0], O_AD)) {
        ad_validate(v, args[0]);
        result = ad_record(v, AD_NN_PATCHES, result, args[0], nil(), 0, axes);
    }
    Obj *record = list(v);
    append(v, record, result);
    append(v, record, integer(h));
    append(v, record, integer(w));
    return objval(record);
}

static Val row_max(VM *v, Val value) {
    TypedTensor t = matrix(v, value);
    int dims[] = {t.shape[0], 1};
    Obj *out = typed_new(v, DT_F64, 2, dims);
    double *dst = (double *)typed_element(&out->as.tensor, 0);
    size_t width = (size_t)t.shape[1];
    for (int i = 0; i < dims[0]; i++) {
        double maximum = -INFINITY;
        for (size_t j = 0; j < width; j++) {
            double x = item(&t, (size_t)i * width + j);
            if (!isfinite(x))
                vmerror_kind(v, "nonfinite", "nn logits must be finite");
            maximum = fmax(maximum, x);
        }
        dst[i] = maximum;
    }
    return objval(out);
}

static TypedTensor label_tensor(VM *v, Val target, int rows) {
    if (!isobj(target, O_TYPED_TENSOR))
        vmerror_kind(v, "dtype", "nn labels must be an integer tensor");
    TypedTensor t = target.o->as.tensor;
    if (t.rank != 1 || t.shape[0] != rows)
        vmerror_kind(v, "shape", "nn requires one label per example");
    if (dtype_info[t.dtype].kind != SC_INT)
        vmerror_kind(v, "dtype", "nn labels must be integer class indices");
    return t;
}

static int label(VM *v, const TypedTensor *t, size_t i, int classes) {
    int64_t k = dtype_load(t->dtype, typed_element(t, typed_offset(t, i))).i;
    if (k < 0 || k >= classes)
        vmerror_kind(v, "domain", "nn class index is outside the logits axis");
    return (int)k;
}

static Val class_values(VM *v, Val input, Val target) {
    TypedTensor x = matrix(v, input);
    int rows = x.shape[0], width = x.shape[1];
    TypedTensor y = label_tensor(v, target, rows);
    Obj *out = typed_new(v, DT_F64, 1, &rows);
    bool tracked = isobj(input, O_AD);
    Obj *indices = tracked ? typed_new(v, DT_F64, 1, &rows) : NULL;
    double *dst = (double *)typed_element(&out->as.tensor, 0);
    double *saved = tracked ? (double *)typed_element(&indices->as.tensor, 0) : NULL;
    for (int i = 0; i < rows; i++) {
        int k = label(v, &y, (size_t)i, width);
        dst[i] = item(&x, (size_t)i * width + k);
        if (saved)
            saved[i] = k;
    }
    Val out_value = objval(out);
    return tracked ? ad_record(v, AD_NN_CLASS, out_value, input, objval(indices), width, NULL)
                   : out_value;
}

static Val accuracy(VM *v, Val input, Val target) {
    TypedTensor x = matrix(v, input);
    int rows = x.shape[0], width = x.shape[1], correct = 0;
    TypedTensor y = label_tensor(v, target, rows);
    for (int i = 0; i < rows; i++) {
        double maximum = -INFINITY;
        int winner = 0;
        for (int j = 0; j < width; j++) {
            double value = item(&x, (size_t)i * width + j);
            if (!isfinite(value))
                vmerror_kind(v, "nonfinite", "nn logits must be finite");
            if (value > maximum) {
                winner = j;
                maximum = value;
            }
        }
        correct += winner == label(v, &y, (size_t)i, width);
    }
    return number((double)correct / rows);
}

static Val dataset_size(VM *v, Val x, Val y) {
    TypedTensor a = nn_tensor(v, x), b = typed_tensor(v, y);
    if (a.shape[0] != b.shape[0])
        vmerror_kind(v, "shape", "nn dataset tensors must share the leading sample axis");
    return integer(a.shape[0]);
}

Val nn_call(VM *v, int id, int argc, Val *a) {
    static const int arities[] = {1, 2, 1, 1, 5, 2, 2, 2, 2, 3, 3, 3, 2, 1, 1};
    _Static_assert(sizeof arities / sizeof *arities == sizeof names / sizeof *names, "nn arities");
    int op = id - NN_BASE;
    if (op < FEATURES || op > FINITE || argc < arities[op] ||
        argc > arities[op] + (op == SAVE ? 2 : op == ADAM || op == ADAMW || op == LOAD))
        vmerror_kind(v, "arity", "invalid nn argument count");
    switch (op) {
    case FEATURES:
        return integer(matrix(v, a[0]).shape[0]);
    case SAME_SHAPE: {
        TypedTensor x = nn_tensor(v, a[0]), y = nn_tensor(v, a[1]);
        same_shape(v, &x, &y);
        return nil();
    }
    case ROW_MAX:
        return row_max(v, a[0]);
    case RELU:
        (void)nn_tensor(v, a[0]);
        return ad_unary(v, AD_RELU, a[0], nil());
    case PATCHES:
        return patches(v, a);
    case BIAS:
        bias(v, a[0], a[1]);
        return nil();
    case CLASS_VALUES:
        return class_values(v, a[0], a[1]);
    case ACCURACY:
        return accuracy(v, a[0], a[1]);
    case DATASET_SIZE:
        return dataset_size(v, a[0], a[1]);
    case SGD:
        return nn_sgd(v, a[0], a[1], a[2]);
    case ADAM:
    case ADAMW:
        return nn_adam(v, a[0], a[1], a[2], argc == 4 ? a[3] : nil(), op == ADAMW);
    case SAVE:
        return nn_save(v, a[0], a[1], argc >= 3 ? a[2] : nil(), argc == 4 ? a[3] : nil());
    case LOAD:
        return nn_load(v, a[0], argc == 2 ? a[1] : nil());
    case FINITE: {
        TypedTensor t = nn_tensor(v, a[0]);
        for (size_t i = 0; i < t.n; i++)
            if (!isfinite(item(&t, i)))
                vmerror_kind(v, "nonfinite", "nn operation exceeds the Float64 range");
        return a[0];
    }
    }
    return nil();
}
