// The body of k_file (tests/run/wgsl.c): y = a * x + y. Helpers at module
// scope, before and after main.
fn saxpy_mad(a: f32, x: f32, y: f32) -> f32 {
  return fma(a, x, saxpy_keep(y));
}

fn main() {
  let i = $koi_global_id.x;
  if (i < $n) {
    $y[i] = saxpy_mad($a, $x[i], $y[i]);
  }
}

/* A helper after main. */
fn saxpy_keep(y: f32) -> f32 { return y; }
