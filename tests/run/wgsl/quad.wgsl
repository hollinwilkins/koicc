// vs_file: corners from an explicitly bound buffer; returns the C struct VsOut.
fn main() -> $VsOut {
  let c = $corners[$koi_vertex_index];
  return $VsOut(vec4<f32>(c, 0.0, 1.0), c * 0.5 + 0.5);
}
