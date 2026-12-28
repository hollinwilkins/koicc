/* The example's scenes: each draws a frame into a texture, with Koi's
 * generic API, on whichever backend shows it. */
#ifndef EXAMPLE_SCENES_H
#define EXAMPLE_SCENES_H

#include <koi.h>

typedef struct example_scene {
  const char *name;
  const char *description;
  /* Its resources on the current context, before its first frame. */
  koi_result (*init)(void);
  /* Before each frame, outside the frame's commands: resources that depend
   * on the target's size (NULL: none). */
  koi_result (*prepare)(int width, int height);
  /* A frame into target (width x height, RGBA8 or BGRA8), at t seconds. */
  koi_result (*draw)(koi_texture *target, int width, int height, float t);
  /* Its resources freed. */
  void (*release)(void);
} example_scene;

extern const example_scene example_scenes[];
extern const int example_scenes_n;

const example_scene *example_find_scene(const char *name);

#endif
