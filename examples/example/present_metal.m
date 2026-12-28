/* example_present's Cocoa side (macOS): the window's CAMetalLayer, and a
 * frame shown in it. Objective-C, compiled by the system's compiler;
 * present.c calls it with plain pointers. */

#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

/* The window's layer, its contents kept at the top left (not stretched
 * while the window is live resized), at the window's backing scale; BGRA8,
 * sRGB. device NULL: set later (by WebGPU's surface, or MoltenVK's). */
void *example_present__metal_layer(GLFWwindow *window, void *device) {
  NSWindow *ns_window = glfwGetCocoaWindow(window);
  CAMetalLayer *layer = [CAMetalLayer layer];
  if (device != NULL) layer.device = (id<MTLDevice>)device;
  layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
  layer.framebufferOnly = NO;
  [layer setContentsGravity:kCAGravityTopLeft];
  [layer setContentsScale:[ns_window backingScaleFactor]];
  CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  layer.colorspace = space;
  CGColorSpaceRelease(space);
  [ns_window.contentView setWantsLayer:YES];
  [ns_window.contentView setLayer:layer];
  return layer;
}

/* The layer's contents' scale (MoltenVK's swapchain sizes its drawables). */
void example_present__metal_scale(void *layer_, double scale) {
  CAMetalLayer *layer = (CAMetalLayer *)layer_;
  if (layer.contentsScale != scale) layer.contentsScale = scale;
}

/* (a frame's drawable read back into bgra, if not NULL, once it is drawn) */
static void metal_read(id<MTLCommandBuffer> commands, id<MTLTexture> texture, int width, int height,
                       unsigned char *bgra) {
  if (bgra == NULL) return;
  size_t stride = (size_t)width * 4u;
  id<MTLBuffer> buffer = [texture.device newBufferWithLength:stride * (size_t)height
                                                      options:MTLResourceStorageModeShared];
  id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
  [blit copyFromTexture:texture
               sourceSlice:0
               sourceLevel:0
              sourceOrigin:MTLOriginMake(0, 0, 0)
                sourceSize:MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1)
                  toBuffer:buffer
         destinationOffset:0
    destinationBytesPerRow:stride
  destinationBytesPerImage:stride * (size_t)height];
  [blit endEncoding];
  [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
    (void)done;
    memcpy(bgra, buffer.contents, stride * (size_t)height);
    [buffer release];
  }];
}

/* A frame: the layer's next drawable (width by height, at scale), and
 * encode(command buffer, its texture, user) recorded into a command buffer
 * of queue, which presents it and is committed. 0: no drawable (nothing
 * shown); -1: encode failed. */
int example_present__metal_frame(void *layer_, void *queue_, int width, int height, double scale,
                                 int (*encode)(void *command_buffer, void *texture, void *user), void *user,
                                 unsigned char *capture) {
  @autoreleasepool {
    CAMetalLayer *layer = (CAMetalLayer *)layer_;
    CGSize size = layer.drawableSize;
    if ((int)size.width != width || (int)size.height != height) layer.drawableSize = CGSizeMake(width, height);
    if (layer.contentsScale != scale) layer.contentsScale = scale;
    id<CAMetalDrawable> drawable = [layer nextDrawable];
    if (drawable == nil) return 0;
    id<MTLCommandBuffer> buffer = [(id<MTLCommandQueue>)queue_ commandBuffer];
    int ok = encode(buffer, drawable.texture, user);
    metal_read(buffer, drawable.texture, width, height, capture);
    [buffer presentDrawable:drawable];
    [buffer commit];
    if (capture != NULL) [buffer waitUntilCompleted];
    return ok ? 1 : -1;
  }
}
