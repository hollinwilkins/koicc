/* shared_context.h - forced into the examples (-include) when they are built
 * into a Unity test binary: their contexts become the shared one. */
#include <koi.h>
koi_result cwt_shared_context(koi_context **out);
#define koi_init(order, out) cwt_shared_context(out)
#define koiw_init(out) cwt_shared_context(out)
#define koi_context_destroy(ctx) ((void)(ctx))
