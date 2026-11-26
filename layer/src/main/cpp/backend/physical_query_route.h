#pragma once
#include <optional>

namespace vkfix {
enum class NativeQuery2Route { Legacy, Core, KHR };

namespace backend {
// Tracked instances permit exactly one spelling. Internal handles without
// instance metadata retain the loader's Core-then-KHR lookup order.
template<class Function, class Resolve>
Function resolve_physical_query(std::optional<NativeQuery2Route> route, Resolve resolve,
                                const char* core, const char* khr) {
    if (route == NativeQuery2Route::Legacy) return nullptr;
    if (route == NativeQuery2Route::KHR) return resolve(khr);
    Function function = resolve(core);
    if (function || route) return function;
    return resolve(khr);
}
}
}
