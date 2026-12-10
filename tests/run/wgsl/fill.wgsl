// The GPU body of k_fill: twice the value, so tests can tell it from the C body.
fn main() {
  $out[$koi_global_id.x] = 2 * $v;
}
