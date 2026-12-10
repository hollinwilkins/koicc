// koi_jspi.js - linked into JSPI builds by koicc (--post-js).
// Counts JS calls into wasm through WebAssembly.promising exports (such as
// main). The runtime checks the count before blocking: with none active, a
// blocking call would trap with a bare SuspendError, so Koi reports a clear
// error instead.
var koiPromisingDepth = 0;
if (typeof Asyncify !== 'undefined' && Asyncify.makeAsyncFunction) {
  var koiMakeAsyncFunction = Asyncify.makeAsyncFunction;
  Asyncify.makeAsyncFunction = (original) => {
    var promising = koiMakeAsyncFunction(original);
    return (...args) => {
      koiPromisingDepth++;
      var result;
      try {
        result = promising(...args);
      } catch (e) {
        koiPromisingDepth--;
        throw e;
      }
      return Promise.resolve(result).finally(() => { koiPromisingDepth--; });
    };
  };
}
