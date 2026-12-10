/* shared_context.h - forced into the examples (-include) when they are built
 * into a Unity test binary: their contexts become the shared one. */
#include <cwua.h>
cw_result cwt_shared_context(cw_context **out);
#define cw_init_default(out) cwt_shared_context(out)
#define cw_context_destroy(ctx) ((void)(ctx))
