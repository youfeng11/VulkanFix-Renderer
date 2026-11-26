#pragma once
#include "vk_common.h"
#include "backend/shader_capabilities.h"
#include <memory>
#include <vector>

struct FeatureQueryDispatch {
  PFN_vkGetPhysicalDeviceFeatures2 features2;
  PFN_vkGetPhysicalDeviceFeatures features;
  PFN_vkGetPhysicalDeviceProperties properties;
  PFN_vkEnumerateDeviceExtensionProperties extensions;
  PFN_vkGetPhysicalDeviceProperties2 properties2;
};

// Bridge the 1.2 aggregate feature structs to individual promoted structures
// on older drivers. Query results are folded back only after module post-hooks.
class PromotedFeatureQuery {
public:
  PromotedFeatureQuery(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2 *features,
                       FeatureQueryDispatch dispatch);
  ~PromotedFeatureQuery();
  void query_native();
  uint32_t native_api_version() const;
  PromotedFeatureQuery(const PromotedFeatureQuery &) = delete;
  PromotedFeatureQuery &operator=(const PromotedFeatureQuery &) = delete;

private:
  struct State;
  std::unique_ptr<State> state;
};

// Owns a private input chain for vkCreateDevice, including its generated
// promotion nodes. Never mutates the application's structures, even in nested
// or concurrent device creations.
class PromotedDeviceFeatures {
public:
  PromotedDeviceFeatures(VkPhysicalDevice physical, VkDeviceCreateInfo &info,
                         std::vector<const char *> &extensions, FeatureQueryDispatch dispatch);
  vkfix::SubgroupBroadcastSupport broadcast_support() const;
  ~PromotedDeviceFeatures();
  VkResult result() const;
  PromotedDeviceFeatures(const PromotedDeviceFeatures &) = delete;
  PromotedDeviceFeatures &operator=(const PromotedDeviceFeatures &) = delete;

private:
  struct State;
  std::unique_ptr<State> state;
};

PFN_vkGetPhysicalDeviceFeatures2
native_features2_proc(VkPhysicalDevice physical = VK_NULL_HANDLE);
