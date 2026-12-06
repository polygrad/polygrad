#include <assert.h>
#include <stdio.h>
#include "../src/frontend.h"
#include "fail_allocation.h"
#include "../src/device.c"

int main(void) {
  PolyCtx *ctx = poly_ctx_new();
  assert(ctx);
  float data[] = {3, 5};
  int64_t shape[] = {2};
  PolyTensor *tensor = poly_tensor_from_host_by_id(
      ctx, data, sizeof(data), poly_dtype_id_by_name("float32"), shape, 1
  );
  assert(tensor);
  PolyUOp *buffer = (PolyUOp *)poly_uop_get_buffer_identity(poly_tensor_uop(tensor));
  assert(buffer);
  PolyUOp *buffers[17];
  void *destinations[17];
  size_t sizes[17];
  float values[17][2];
  for (int i = 0; i < 17; i++) {
    buffers[i] = buffer;
    destinations[i] = values[i];
    sizes[i] = sizeof(data);
    values[i][0] = values[i][1] = -1;
  }
  PolyErrorScope scope;
  poly_error_begin(ctx, &scope, "read scratch allocation");
  /* Small batches need no heap scratch, including while allocation fails. */
  fail_allocation_at(0);
  assert(poly_buffer_read_many(ctx, buffers, destinations, sizes, 1) == 0);
  assert(poly_buffer_read_many(ctx, buffers, destinations, sizes, 16) == 0);
  assert(allocation_count == 0);
  for (int i = 0; i < 16; i++)
    assert(values[i][0] == 3 && values[i][1] == 5);
  fail_allocation_at(0);
  assert(poly_buffer_read_many(ctx, buffers, destinations, sizes, 17) == -1);
  assert(allocation_count == 1 && values[16][0] == -1);
  fail_allocation_at(-1);
  assert(poly_buffer_read_many(ctx, buffers, destinations, sizes, 17) == 0);
  assert(values[16][0] == 3 && values[16][1] == 5);
  /* Validate every source before writing any destination, on both paths. */
  for (int n = 16; n <= 17; n++) {
    values[0][0] = -1;
    sizes[n - 1]++;
    assert(poly_buffer_read_many(ctx, buffers, destinations, sizes, n) == -1);
    assert(values[0][0] == -1);
    sizes[n - 1]--;
  }
  assert(poly_buffer_read_many(ctx, NULL, NULL, NULL, 0) == 0);
  poly_error_end(ctx, &scope, 0);
  poly_tensor_release(tensor);
  poly_ctx_destroy(ctx);
  puts("buffer reads: stack/heap scratch, OOM, validation and retry passed");
  return 0;
}
