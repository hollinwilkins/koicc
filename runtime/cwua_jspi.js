// cwua_jspi.js - linked into JSPI builds by cwuacc (--post-js).
// Counts JS calls into wasm through WebAssembly.promising exports (such as
// main). The runtime checks the count before blocking: with none active, a
// blocking call would trap with a bare SuspendError, so CWUA reports a clear
// error instead.
var cwuaPromisingDepth = 0;
if (typeof Asyncify !== 'undefined' && Asyncify.makeAsyncFunction) {
  var cwuaMakeAsyncFunction = Asyncify.makeAsyncFunction;
  Asyncify.makeAsyncFunction = (original) => {
    var promising = cwuaMakeAsyncFunction(original);
    return (...args) => {
      cwuaPromisingDepth++;
      var result;
      try {
        result = promising(...args);
      } catch (e) {
        cwuaPromisingDepth--;
        throw e;
      }
      return Promise.resolve(result).finally(() => { cwuaPromisingDepth--; });
    };
  };
}
