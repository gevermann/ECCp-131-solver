/*
 * Portable Vulkan 1.1 Compute GPU host bridge & C ABI for Certicom ECCp-131 solver.
 *
 * Unlocks Windows & Linux AMD GPUs (GCN/Vega including Radeon RX Vega 11, RDNA 1/2/3/4),
 * Intel Arc GPUs, Apple MoltenVK, NVIDIA fallback, and Mesa Lavapipe CI testing.
 *
 * Zero compile-time Vulkan SDK dependency (self-contained Khronos Vulkan 1.1 ABI structs
 * verified by _Static_assert + embedded SPIR-V 1.3 shaders in eccp131_vulkan_spv.h).
 * Zero link-time driver dependency (dynamically loads vulkan-1.dll / libvulkan.so.1 /
 * libvulkan.1.dylib at runtime; cleanly reports 0 devices if Vulkan is not installed).
 *
 * Build:
 *   Linux:   cc -O3 -std=c11 -Wall -Wextra -fPIC -shared native/eccp131_vulkan.c -ldl -lpthread -o native/libeccp131_vulkan.so
 *   Windows: cl /nologo /O2 /MT /std:c11 /W3 /LD native\eccp131_vulkan.c /Fe:native\eccp131_vulkan.dll
 *   macOS:   cc -O3 -std=c11 -Wall -Wextra -fPIC -shared native/eccp131_vulkan.c -o native/libeccp131_vulkan.dylib
 */

#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define ECCP131_API __declspec(dllexport)
#if defined(_WIN64)
#define VKAPI_CALL
#else
#define VKAPI_CALL __stdcall
#endif
#else
#include <dlfcn.h>
#include <pthread.h>
#define ECCP131_API __attribute__((visibility("default")))
#define VKAPI_CALL
#endif

#include "eccp131_vulkan_spv.h"

#define ECCP131_VULKAN_ABI_VERSION 1u
#define TABLE_LEN 256u
#define VK_MAX_ENUM_DEVS 64u
#define VK_NUM_BINDINGS 14u

static const uint32_t MASK28          = 0x0fffffffu;
static const uint64_t SNAP_MASK       = 1023ULL;
static const uint32_t SNAP_WINDOW     = 16u;
static const size_t   INIT_CHUNK_DISCRETE   = 16384u;
static const size_t   INIT_CHUNK_INTEGRATED = 4096u;
static const size_t   INIT_CHUNK_CPU        = 1024u;
static const uint32_t CATCHUP_WGS     = 64u;
static const uint32_t CATCHUP_WG_SIZE = 64u;

/* Watchdog-safe per-command-buffer weighted step budgets (well under Windows 2.0s WDDM TDR) */
static const uint64_t DEFAULT_CB_BUDGET_DISCRETE         = 67108864ULL; /* 64M weighted steps (~10-60ms on discrete GPUs) */
static const uint64_t DEFAULT_CB_BUDGET_INTEGRATED_LARGE = 67108864ULL; /* 64M weighted steps (>=8 GB unified/APU GPUs) */
static const uint64_t DEFAULT_CB_BUDGET_INTEGRATED       = 4194304ULL;  /* 4M weighted steps (~20-40ms on RX Vega 11) */
static const uint64_t DEFAULT_CB_BUDGET_CPU              = 1048576ULL;  /* 1M weighted steps (Lavapipe CI) */

/* Certicom ECCp-131 prime p in 5x28-bit little-endian limbs (R = 2^140) */
static const uint32_t P0 = 0x0b3abc0bu;
static const uint32_t P1 = 0x04c43186u;
static const uint32_t P2 = 0x069e3319u;
static const uint32_t P3 = 0x043f2934u;
static const uint32_t P4 = 0x00048e1du;

static const uint32_t N0INV28 = 0x085b105du;

static const uint32_t A_M0 = 0x099c805fu;
static const uint32_t A_M1 = 0x0e2a2234u;
static const uint32_t A_M2 = 0x01010b35u;
static const uint32_t A_M3 = 0x0a92e521u;
static const uint32_t A_M4 = 0x00026dc2u;

static const uint32_t B_M0 = 0x040d5d13u;
static const uint32_t B_M1 = 0x09ba4a39u;
static const uint32_t B_M2 = 0x0954e793u;
static const uint32_t B_M3 = 0x0359389fu;
static const uint32_t B_M4 = 0x0000fdc7u;

/* ==========================================================================
 * MINIMAL SELF-CONTAINED KHRONOS VULKAN 1.1 C ABI DEFINITIONS
 * (Sizes and offsets verified against Khronos vulkan_core.h via _Static_assert)
 * ========================================================================== */

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t  VkResult;

#define VK_SUCCESS 0
#define VK_INCOMPLETE 5
#define VK_FALSE 0u
#define VK_TRUE  1u
#define VK_WHOLE_SIZE (~(uint64_t)0ULL)
#define VK_MAKE_VERSION(major, minor, patch) ((((uint32_t)(major)) << 22) | (((uint32_t)(minor)) << 12) | ((uint32_t)(patch)))

typedef struct VkInstance_T         *VkInstance;
typedef struct VkPhysicalDevice_T   *VkPhysicalDevice;
typedef struct VkDevice_T           *VkDevice;
typedef struct VkQueue_T            *VkQueue;
typedef struct VkCommandBuffer_T    *VkCommandBuffer;

/* Non-dispatchable handles are always uint64_t on 64-bit platforms */
#if defined(_WIN64) || defined(__LP64__) || defined(__x86_64__) || defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
#define VK_DEFINE_ND_HANDLE(name) typedef struct name##_T *name
#else
#define VK_DEFINE_ND_HANDLE(name) typedef uint64_t name
#endif
VK_DEFINE_ND_HANDLE(VkDeviceMemory);
VK_DEFINE_ND_HANDLE(VkBuffer);
VK_DEFINE_ND_HANDLE(VkShaderModule);
VK_DEFINE_ND_HANDLE(VkPipelineCache);
VK_DEFINE_ND_HANDLE(VkPipelineLayout);
VK_DEFINE_ND_HANDLE(VkPipeline);
VK_DEFINE_ND_HANDLE(VkDescriptorSetLayout);
VK_DEFINE_ND_HANDLE(VkDescriptorPool);
VK_DEFINE_ND_HANDLE(VkDescriptorSet);
VK_DEFINE_ND_HANDLE(VkCommandPool);
VK_DEFINE_ND_HANDLE(VkFence);

#define VK_NULL_HANDLE 0

typedef void (VKAPI_CALL *PFN_vkVoidFunction)(void);

typedef enum {
    VK_STRUCTURE_TYPE_APPLICATION_INFO                  = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO              = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO          = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO                       = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO              = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO                 = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO         = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO      = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO       = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO       = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO      = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET              = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO          = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO      = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO         = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER                    = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2      = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000
} VkStructureType;

typedef enum {
    VK_PHYSICAL_DEVICE_TYPE_OTHER          = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU   = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU    = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU            = 4
} VkPhysicalDeviceType;

#define VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR 0x00000001u
#define VK_QUEUE_GRAPHICS_BIT                            0x00000001u
#define VK_QUEUE_COMPUTE_BIT                             0x00000002u
#define VK_SHADER_STAGE_COMPUTE_BIT                      0x00000020u
#define VK_DESCRIPTOR_TYPE_STORAGE_BUFFER                7u
#define VK_SHARING_MODE_EXCLUSIVE                        0u
#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT                 0x00000001u
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT                 0x00000002u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT               0x00000020u
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT              0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT              0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT             0x00000004u
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT               0x00000008u
#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT                  0x00000001u
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT  0x00000002u
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY                  0u
#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT      0x00000001u
#define VK_PIPELINE_BIND_POINT_COMPUTE                   1u
#define VK_ACCESS_SHADER_READ_BIT                        0x00000020u
#define VK_ACCESS_SHADER_WRITE_BIT                       0x00000040u
#define VK_ACCESS_TRANSFER_READ_BIT                      0x00000800u
#define VK_ACCESS_TRANSFER_WRITE_BIT                     0x00001000u
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT             0x00000800u
#define VK_PIPELINE_STAGE_TRANSFER_BIT                   0x00001000u
#define VK_SUBGROUP_FEATURE_BASIC_BIT                    0x00000001u
#define VK_SUBGROUP_FEATURE_VOTE_BIT                     0x00000002u

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    const char     *pApplicationName;
    uint32_t        applicationVersion;
    const char     *pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
} VkApplicationInfo;

typedef struct {
    VkStructureType          sType;
    const void              *pNext;
    VkFlags                  flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char *const       *ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char *const       *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    char     extensionName[256];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct {
    uint64_t raw[63]; /* 504 bytes, 8-byte aligned matching Khronos VkPhysicalDeviceLimits */
} VkPhysicalDeviceLimits;

typedef struct {
    uint32_t               apiVersion;
    uint32_t               driverVersion;
    uint32_t               vendorID;
    uint32_t               deviceID;
    VkPhysicalDeviceType   deviceType;
    char                   deviceName[256];
    uint8_t                pipelineCacheUUID[16];
    VkPhysicalDeviceLimits limits;
    uint32_t               sparseProperties[5];
} VkPhysicalDeviceProperties;

typedef struct {
    VkStructureType            sType;
    void                      *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct {
    VkStructureType sType;
    void           *pNext;
    uint32_t        subgroupSize;
    VkFlags         supportedStages;
    VkFlags         supportedOperations;
    VkBool32        quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;

typedef struct {
    VkBool32 features[55]; /* 220 bytes; shaderInt64 is index 40 (offset 160) */
} VkPhysicalDeviceFeatures;

typedef struct {
    VkFlags  queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags      flags;
} VkMemoryHeap;

typedef struct {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
    uint32_t        queueCount;
    const float    *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    VkStructureType                 sType;
    const void                     *pNext;
    VkFlags                         flags;
    uint32_t                        queueCreateInfoCount;
    const VkDeviceQueueCreateInfo  *pQueueCreateInfos;
    uint32_t                        enabledLayerCount;
    const char *const              *ppEnabledLayerNames;
    uint32_t                        enabledExtensionCount;
    const char *const              *ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    uint32_t        sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    size_t          codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct {
    uint32_t    binding;
    uint32_t    descriptorType;
    uint32_t    descriptorCount;
    VkFlags     stageFlags;
    const void *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    VkStructureType                     sType;
    const void                         *pNext;
    VkFlags                             flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
    VkFlags  stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct {
    VkStructureType              sType;
    const void                  *pNext;
    VkFlags                      flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const VkPushConstantRange   *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
    uint32_t constantID;
    uint32_t offset;
    size_t   size;
} VkSpecializationMapEntry;

typedef struct {
    uint32_t                        mapEntryCount;
    const VkSpecializationMapEntry *pMapEntries;
    size_t                          dataSize;
    const void                     *pData;
} VkSpecializationInfo;

typedef struct {
    VkStructureType             sType;
    const void                 *pNext;
    VkFlags                     flags;
    VkFlags                     stage;
    VkShaderModule              module;
    const char                 *pName;
    const VkSpecializationInfo *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
    VkStructureType                 sType;
    const void                     *pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct {
    uint32_t type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    VkStructureType             sType;
    const void                 *pNext;
    VkFlags                     flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
    VkStructureType              sType;
    const void                  *pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    VkStructureType               sType;
    const void                   *pNext;
    VkDescriptorSet               dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    uint32_t                      descriptorType;
    const void                   *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const void                   *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkCommandPool   commandPool;
    uint32_t        level;
    uint32_t        commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    const void     *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         srcAccessMask;
    VkFlags         dstAccessMask;
} VkMemoryBarrier;

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct {
    VkStructureType        sType;
    const void            *pNext;
    uint32_t               waitSemaphoreCount;
    const void            *pWaitSemaphores;
    const VkFlags         *pWaitDstStageMask;
    uint32_t               commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t               signalSemaphoreCount;
    const void            *pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
} VkFenceCreateInfo;

/* Verify Khronos Vulkan 1.1 ABI struct sizes & critical offsets on 64-bit targets */
_Static_assert(sizeof(VkPhysicalDeviceLimits) == 504, "VkPhysicalDeviceLimits size");
_Static_assert(sizeof(VkPhysicalDeviceProperties) == 824, "VkPhysicalDeviceProperties size");
_Static_assert(offsetof(VkPhysicalDeviceProperties, limits) == 296, "VkPhysicalDeviceProperties.limits offset");
_Static_assert(sizeof(VkPhysicalDeviceProperties2) == 840, "VkPhysicalDeviceProperties2 size");
_Static_assert(offsetof(VkPhysicalDeviceProperties2, properties) == 16, "VkPhysicalDeviceProperties2.properties offset");
_Static_assert(sizeof(VkPhysicalDeviceSubgroupProperties) == 32, "VkPhysicalDeviceSubgroupProperties size");
_Static_assert(sizeof(VkPhysicalDeviceFeatures) == 220, "VkPhysicalDeviceFeatures size");
_Static_assert(sizeof(VkPhysicalDeviceMemoryProperties) == 520, "VkPhysicalDeviceMemoryProperties size");
_Static_assert(offsetof(VkPhysicalDeviceMemoryProperties, memoryHeapCount) == 260, "memoryHeapCount offset");
_Static_assert(offsetof(VkPhysicalDeviceMemoryProperties, memoryHeaps) == 264, "memoryHeaps offset");
_Static_assert(sizeof(VkDeviceCreateInfo) == 72, "VkDeviceCreateInfo size");
_Static_assert(sizeof(VkBufferCreateInfo) == 56, "VkBufferCreateInfo size");
_Static_assert(sizeof(VkComputePipelineCreateInfo) == 96, "VkComputePipelineCreateInfo size");
_Static_assert(sizeof(VkWriteDescriptorSet) == 64, "VkWriteDescriptorSet size");
_Static_assert(sizeof(VkSubmitInfo) == 72, "VkSubmitInfo size");

/* Exact offsets inside VkPhysicalDeviceLimits (verified against vulkan_core.h) */
static uint32_t vk_limit_u32(const VkPhysicalDeviceLimits *lim, size_t byte_off) {
    uint32_t v = 0u;
    memcpy(&v, ((const uint8_t *)lim) + byte_off, sizeof(uint32_t));
    return v;
}
#define LIM_MAX_STORAGE_BUFFER_RANGE(lim)    vk_limit_u32(&(lim), 28u)  /* maxStorageBufferRange */
#define LIM_MAX_PUSH_CONSTANTS_SIZE(lim)     vk_limit_u32(&(lim), 32u)  /* maxPushConstantsSize */
#define LIM_MAX_PER_STAGE_SSBOS(lim)         vk_limit_u32(&(lim), 76u)  /* maxPerStageDescriptorStorageBuffers */
#define LIM_MAX_DESCRIPTOR_SET_SSBOS(lim)    vk_limit_u32(&(lim), 108u) /* maxDescriptorSetStorageBuffers */
#define LIM_MAX_COMPUTE_SHMEM(lim)           vk_limit_u32(&(lim), 216u) /* maxComputeSharedMemorySize */
#define LIM_MAX_COMPUTE_WG_COUNT_X(lim)      vk_limit_u32(&(lim), 220u) /* maxComputeWorkGroupCount[0] */
#define LIM_MAX_COMPUTE_WG_INVOCATIONS(lim)  vk_limit_u32(&(lim), 232u) /* maxComputeWorkGroupInvocations */
#define LIM_MAX_COMPUTE_WG_SIZE_X(lim)       vk_limit_u32(&(lim), 236u) /* maxComputeWorkGroupSize[0] */
#define FEAT_SHADER_INT64_IDX 40u /* offset 160 / 4 */

/* Vulkan Function Pointer Typedefs */
typedef PFN_vkVoidFunction (VKAPI_CALL *PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef PFN_vkVoidFunction (VKAPI_CALL *PFN_vkGetDeviceProcAddr)(VkDevice, const char *);
typedef VkResult (VKAPI_CALL *PFN_vkEnumerateInstanceExtensionProperties)(const char *, uint32_t *, VkExtensionProperties *);
typedef VkResult (VKAPI_CALL *PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void     (VKAPI_CALL *PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void     (VKAPI_CALL *PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void     (VKAPI_CALL *PFN_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
typedef void     (VKAPI_CALL *PFN_vkGetPhysicalDeviceFeatures)(VkPhysicalDevice, VkPhysicalDeviceFeatures *);
typedef void     (VKAPI_CALL *PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void     (VKAPI_CALL *PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
typedef VkResult (VKAPI_CALL *PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char *, uint32_t *, VkExtensionProperties *);
typedef VkResult (VKAPI_CALL *PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
typedef void     (VKAPI_CALL *PFN_vkDestroyDevice)(VkDevice, const void *);
typedef void     (VKAPI_CALL *PFN_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
typedef VkResult (VKAPI_CALL *PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
typedef void     (VKAPI_CALL *PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
typedef void     (VKAPI_CALL *PFN_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
typedef VkResult (VKAPI_CALL *PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
typedef void     (VKAPI_CALL *PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (VKAPI_CALL *PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
typedef void     (VKAPI_CALL *PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (VKAPI_CALL *PFN_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
typedef void     (VKAPI_CALL *PFN_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
typedef void     (VKAPI_CALL *PFN_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
typedef void     (VKAPI_CALL *PFN_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
typedef void     (VKAPI_CALL *PFN_vkDestroyPipeline)(VkDevice, VkPipeline, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
typedef void     (VKAPI_CALL *PFN_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
typedef void     (VKAPI_CALL *PFN_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
typedef void     (VKAPI_CALL *PFN_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
typedef VkResult (VKAPI_CALL *PFN_vkResetCommandBuffer)(VkCommandBuffer, VkFlags);
typedef VkResult (VKAPI_CALL *PFN_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
typedef VkResult (VKAPI_CALL *PFN_vkEndCommandBuffer)(VkCommandBuffer);
typedef void     (VKAPI_CALL *PFN_vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
typedef void     (VKAPI_CALL *PFN_vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
typedef void     (VKAPI_CALL *PFN_vkCmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void *);
typedef void     (VKAPI_CALL *PFN_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
typedef void     (VKAPI_CALL *PFN_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
typedef void     (VKAPI_CALL *PFN_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
typedef void     (VKAPI_CALL *PFN_vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
typedef VkResult (VKAPI_CALL *PFN_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
typedef void     (VKAPI_CALL *PFN_vkDestroyFence)(VkDevice, VkFence, const void *);
typedef VkResult (VKAPI_CALL *PFN_vkResetFences)(VkDevice, uint32_t, const VkFence *);
typedef VkResult (VKAPI_CALL *PFN_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
typedef VkResult (VKAPI_CALL *PFN_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
typedef VkResult (VKAPI_CALL *PFN_vkDeviceWaitIdle)(VkDevice);

/* ==========================================================================
 * SOLVER ABI STRUCTS (100% BIT-IDENTICAL TO CUDA / METAL / PYTHON)
 * ========================================================================== */

typedef struct {
    uint32_t x, y, z, w;
} uvec4_t;

typedef struct {
    uint32_t x, y;
} uvec2_t;

typedef struct {
    uint32_t v[5];
} u140m;

typedef struct {
    u140m rx_m;
    u140m ry_m;
} TableEntry131;

typedef struct {
    uvec4_t rxp_lo[TABLE_LEN];
    uvec4_t ryp_lo[TABLE_LEN];
    uvec2_t rxy_hi[TABLE_LEN];
} DeviceTable131;

typedef struct {
    uint32_t w;
    uint32_t _pad0;
    uint64_t dp_mask;
    uint64_t max_len;
    uint32_t num_threads;
    uint32_t batch_per_thread;
    uint32_t num_steps;
    uint32_t max_events;
} EccP131Params;

typedef struct {
    uint32_t walk_idx;
    uint32_t kind;
    uint64_t t;
    uint64_t steps;
    uint32_t cycle_len;
    uint32_t _pad;
    u140m x;
    u140m y;
} EccP131Event;

typedef struct {
    uint32_t ev_count;
    uint32_t cycle_count;
    uint32_t escaped_count;
    uint32_t overflow;
} VulkanRunCounters;

typedef struct {
    uint32_t walk_idx;
    uint32_t cycle_len;
} CycleItem131;

typedef struct {
    uint32_t idx;
    uint32_t _pad;
    uint64_t t;
    uint64_t a_lo;
    uint64_t a_hi;
    uint64_t b_lo;
    uint64_t b_hi;
} SlotInitReq131;

typedef struct {
    uint32_t w;
    uint32_t _pad0;
    uint64_t dp_mask;
    uint64_t max_len;
    uint32_t num_threads;
    uint32_t batch_per_thread;
    uint32_t num_steps;
    uint32_t max_events;
    uint32_t save_snap_on_exit;
    uint32_t target_phase;
    uint32_t cycle_count;
    uint32_t _pad1;
} VulkanWalkPush;

typedef struct {
    uint32_t count;
    uint32_t w;
    u140m px_m;
    u140m py_m;
    u140m qx_m;
    u140m qy_m;
    u140m pqx_m;
    u140m pqy_m;
} VulkanInitPush;

_Static_assert(sizeof(uvec4_t) == 16, "uvec4_t size");
_Static_assert(sizeof(uvec2_t) == 8, "uvec2_t size");
_Static_assert(sizeof(u140m) == 20, "u140m size");
_Static_assert(sizeof(TableEntry131) == 40, "TableEntry131 size");
_Static_assert(sizeof(DeviceTable131) == 10240, "DeviceTable131 size");
_Static_assert(sizeof(EccP131Params) == 40, "EccP131Params size");
_Static_assert(sizeof(EccP131Event) == 72, "EccP131Event size");
_Static_assert(sizeof(VulkanRunCounters) == 16, "VulkanRunCounters size");
_Static_assert(sizeof(CycleItem131) == 8, "CycleItem131 size");
_Static_assert(sizeof(SlotInitReq131) == 48, "SlotInitReq131 size");
_Static_assert(sizeof(VulkanWalkPush) == 56, "VulkanWalkPush size");
_Static_assert(sizeof(VulkanInitPush) == 128, "VulkanInitPush size");

/* ==========================================================================
 * HOST FIELD & CURVE VALIDATION HELPERS
 * ========================================================================== */

static int host_u140_lt_p(const u140m *a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    for (int i = 0; i < 5; i++) {
        if ((a->v[i] & ~MASK28) != 0u) return 0;
    }
    for (int i = 4; i >= 0; i--) {
        if (a->v[i] != P[i]) return a->v[i] < P[i] ? 1 : 0;
    }
    return 0;
}

static u140m host_add_p(const u140m *a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    u140m r;
    uint32_t c = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a->v[i] + P[i] + c;
        r.v[i] = (i < 4) ? (t & MASK28) : t;
        c = t >> 28;
    }
    return r;
}

static void host_prebias_ry_ex(const u140m *ry_m, uvec4_t *out_lo, uint32_t *out_hi) {
    u140m r1 = host_add_p(ry_m);
    u140m r2 = host_add_p(&r1);
    out_lo->x = r2.v[0] + (1u << 28);
    out_lo->y = r2.v[1] - 1u + (1u << 28);
    out_lo->z = r2.v[2] - 1u + (1u << 28);
    out_lo->w = r2.v[3] - 1u + (1u << 28);
    *out_hi   = r2.v[4] - 1u;
}

static u140m host_sub_if_ge_p(u140m a) {
    const uint32_t P[5] = {P0, P1, P2, P3, P4};
    uint32_t d[5], bw = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a.v[i] - P[i] - bw;
        d[i] = t & MASK28;
        bw = t >> 31;
    }
    if (bw) return a;
    u140m r = {{d[0], d[1], d[2], d[3], d[4]}};
    return r;
}

static u140m host_add_mod_p_28(u140m a, u140m b) {
    u140m r;
    uint32_t c = 0u;
    for (int i = 0; i < 5; i++) {
        uint32_t t = a.v[i] + b.v[i] + c;
        r.v[i] = (i < 4) ? (t & MASK28) : t;
        c = t >> 28;
    }
    return host_sub_if_ge_p(r);
}

static u140m host_mont_mul28(u140m a, u140m b) {
    const uint64_t P[5] = {P0, P1, P2, P3, P4};
    uint64_t t[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    for (int i = 0; i < 5; i++) {
        uint64_t ai = a.v[i];
        t[0] += ai * b.v[0];
        t[1] += ai * b.v[1];
        t[2] += ai * b.v[2];
        t[3] += ai * b.v[3];
        t[4]  = ai * b.v[4];
        uint64_t m = ((uint32_t)t[0] * N0INV28) & MASK28;
        t[0] += m * P[0];
        t[1] += (t[0] >> 28);
        t[0]  = t[1] + m * P[1];
        t[1]  = t[2] + m * P[2];
        t[2]  = t[3] + m * P[3];
        t[3]  = t[4] + m * P[4];
    }
    u140m r;
    r.v[0] = (uint32_t)t[0] & MASK28; t[1] += (t[0] >> 28);
    r.v[1] = (uint32_t)t[1] & MASK28; t[2] += (t[1] >> 28);
    r.v[2] = (uint32_t)t[2] & MASK28; t[3] += (t[2] >> 28);
    r.v[3] = (uint32_t)t[3] & MASK28;
    r.v[4] = (uint32_t)(t[3] >> 28);
    return host_sub_if_ge_p(r);
}

static int host_u140_on_curve(const u140m *x_m, const u140m *y_m) {
    const u140m a_m = {{A_M0, A_M1, A_M2, A_M3, A_M4}};
    const u140m b_m = {{B_M0, B_M1, B_M2, B_M3, B_M4}};
    u140m y2 = host_mont_mul28(*y_m, *y_m);
    u140m x2 = host_mont_mul28(*x_m, *x_m);
    u140m rhs = host_add_mod_p_28(host_mont_mul28(host_add_mod_p_28(x2, a_m), *x_m), b_m);
    for (int i = 0; i < 5; i++) {
        if (y2.v[i] != rhs.v[i]) return 0;
    }
    return 1;
}

static uint64_t parse_env_u64(const char *name, uint64_t def_val, uint64_t min_val, uint64_t max_val) {
    const char *s = getenv(name);
    if (!s || s[0] < '0' || s[0] > '9') return def_val;
    char *endp = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &endp, 10);
    if (errno != 0 || endp == s || *endp != '\0') return def_val;
    if (v < (unsigned long long)min_val || v > (unsigned long long)max_val) return def_val;
    return (uint64_t)v;
}

static uint32_t parse_env_u32(const char *name, uint32_t def_val, uint32_t min_val, uint32_t max_val) {
    return (uint32_t)parse_env_u64(name, (uint64_t)def_val, (uint64_t)min_val, (uint64_t)max_val);
}

/* ==========================================================================
 * DYNAMIC VULKAN LOADER (ZERO LINK-TIME DEPENDENCY)
 * ========================================================================== */

static PFN_vkGetInstanceProcAddr g_vkGetInstanceProcAddr = NULL;
#ifdef _WIN32
static INIT_ONCE g_vk_init_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK vk_loader_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    HMODULE mod = LoadLibraryA("vulkan-1.dll");
    if (mod) {
        PFN_vkGetInstanceProcAddr fn = (PFN_vkGetInstanceProcAddr)GetProcAddress(mod, "vkGetInstanceProcAddr");
        if (fn) {
            g_vkGetInstanceProcAddr = fn;
        } else {
            FreeLibrary(mod);
        }
    }
    return TRUE;
}
static PFN_vkGetInstanceProcAddr vk_get_loader_proc_addr(void) {
    InitOnceExecuteOnce(&g_vk_init_once, vk_loader_init_cb, NULL, NULL);
    return g_vkGetInstanceProcAddr;
}
#else
static pthread_once_t g_vk_init_once = PTHREAD_ONCE_INIT;
static void vk_loader_init_cb(void) {
#ifdef __APPLE__
    static const char *const cands[] = {
        "libvulkan.1.dylib",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
        "/opt/homebrew/opt/molten-vk/lib/libMoltenVK.dylib",
        "/usr/local/opt/molten-vk/lib/libMoltenVK.dylib",
        NULL
    };
#else
    static const char *const cands[] = {
        "libvulkan.so.1",
        "libvulkan.so",
        NULL
    };
#endif
    for (int i = 0; cands[i] != NULL; i++) {
        void *h = dlopen(cands[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            PFN_vkGetInstanceProcAddr fn = (PFN_vkGetInstanceProcAddr)dlsym(h, "vkGetInstanceProcAddr");
            if (fn) {
                g_vkGetInstanceProcAddr = fn;
                return;
            }
            dlclose(h);
        }
    }
}
static PFN_vkGetInstanceProcAddr vk_get_loader_proc_addr(void) {
    pthread_once(&g_vk_init_once, vk_loader_init_cb);
    return g_vkGetInstanceProcAddr;
}
#endif

/* ==========================================================================
 * INSTANCE CREATION & PHYSICAL DEVICE ENUMERATION / FILTERING
 * ========================================================================== */

typedef struct {
    VkInstance                                 instance;
    PFN_vkDestroyInstance                      DestroyInstance;
    PFN_vkEnumeratePhysicalDevices             EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties          GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2         GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures            GetPhysicalDeviceFeatures;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties    GetPhysicalDeviceMemoryProperties;
    PFN_vkEnumerateDeviceExtensionProperties   EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice                         CreateDevice;
    PFN_vkGetDeviceProcAddr                    GetDeviceProcAddr;
} VkInstDispatch;

static int vk_create_inst(VkInstDispatch *d) {
    memset(d, 0, sizeof(*d));
    PFN_vkGetInstanceProcAddr gipa = vk_get_loader_proc_addr();
    if (!gipa) return -1;

    PFN_vkCreateInstance pCreateInstance = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    PFN_vkEnumerateInstanceExtensionProperties pEnumExt =
        (PFN_vkEnumerateInstanceExtensionProperties)gipa(NULL, "vkEnumerateInstanceExtensionProperties");
    if (!pCreateInstance) return -1;

    int has_portability_enum = 0;
    if (pEnumExt) {
        uint32_t n_ext = 0u;
        VkResult er0 = pEnumExt(NULL, &n_ext, NULL);
        if ((er0 == VK_SUCCESS || er0 == VK_INCOMPLETE) && n_ext > 0u) {
            if (n_ext > 4096u) n_ext = 4096u;
            VkExtensionProperties *exts = (VkExtensionProperties *)calloc(n_ext, sizeof(VkExtensionProperties));
            if (exts) {
                VkResult er1 = pEnumExt(NULL, &n_ext, exts);
                if (er1 == VK_SUCCESS || er1 == VK_INCOMPLETE) {
                    for (uint32_t i = 0; i < n_ext; i++) {
                        if (strcmp(exts[i].extensionName, "VK_KHR_portability_enumeration") == 0) {
                            has_portability_enum = 1;
                            break;
                        }
                    }
                }
                free(exts);
            }
        }
    }

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "eccp131-solver";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "eccp131-vulkan";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_MAKE_VERSION(1, 1, 0);

    const char *inst_exts[1] = {"VK_KHR_portability_enumeration"};
    VkInstanceCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    if (has_portability_enum) {
        ci.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        ci.enabledExtensionCount = 1u;
        ci.ppEnabledExtensionNames = inst_exts;
    }

    if (pCreateInstance(&ci, NULL, &d->instance) != VK_SUCCESS || d->instance == VK_NULL_HANDLE) {
        return -1;
    }

    d->DestroyInstance                      = (PFN_vkDestroyInstance)gipa(d->instance, "vkDestroyInstance");
    d->EnumeratePhysicalDevices             = (PFN_vkEnumeratePhysicalDevices)gipa(d->instance, "vkEnumeratePhysicalDevices");
    d->GetPhysicalDeviceProperties          = (PFN_vkGetPhysicalDeviceProperties)gipa(d->instance, "vkGetPhysicalDeviceProperties");
    d->GetPhysicalDeviceProperties2         = (PFN_vkGetPhysicalDeviceProperties2)gipa(d->instance, "vkGetPhysicalDeviceProperties2");
    d->GetPhysicalDeviceFeatures            = (PFN_vkGetPhysicalDeviceFeatures)gipa(d->instance, "vkGetPhysicalDeviceFeatures");
    d->GetPhysicalDeviceQueueFamilyProperties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(d->instance, "vkGetPhysicalDeviceQueueFamilyProperties");
    d->GetPhysicalDeviceMemoryProperties    = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(d->instance, "vkGetPhysicalDeviceMemoryProperties");
    d->EnumerateDeviceExtensionProperties   = (PFN_vkEnumerateDeviceExtensionProperties)gipa(d->instance, "vkEnumerateDeviceExtensionProperties");
    d->CreateDevice                         = (PFN_vkCreateDevice)gipa(d->instance, "vkCreateDevice");
    d->GetDeviceProcAddr                    = (PFN_vkGetDeviceProcAddr)gipa(d->instance, "vkGetDeviceProcAddr");

    if (!d->DestroyInstance || !d->EnumeratePhysicalDevices || !d->GetPhysicalDeviceProperties ||
        !d->GetPhysicalDeviceFeatures || !d->GetPhysicalDeviceQueueFamilyProperties ||
        !d->GetPhysicalDeviceMemoryProperties || !d->CreateDevice || !d->GetDeviceProcAddr) {
        if (d->DestroyInstance) d->DestroyInstance(d->instance, NULL);
        memset(d, 0, sizeof(*d));
        return -1;
    }
    return 0;
}

typedef struct {
    VkPhysicalDevice                 phys;
    VkPhysicalDeviceProperties       props;
    VkPhysicalDeviceSubgroupProperties subgroup;
    VkPhysicalDeviceMemoryProperties mem_props;
    uint32_t                         compute_qfamily;
    uint64_t                         device_local_bytes;
    uint32_t                         orig_index;
    int                              sort_rank;
    int                              has_portability_subset;
} VkDevEntry;

static int vk_dev_type_rank(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return 0;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 1;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return 2;
        case VK_PHYSICAL_DEVICE_TYPE_OTHER:          return 3;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            return 4;
        default:                                     return 5;
    }
}

static int vk_dev_cmp(const void *pa, const void *pb) {
    const VkDevEntry *a = (const VkDevEntry *)pa;
    const VkDevEntry *b = (const VkDevEntry *)pb;
    if (a->sort_rank != b->sort_rank) return a->sort_rank < b->sort_rank ? -1 : 1;
    if (a->device_local_bytes != b->device_local_bytes) {
        return a->device_local_bytes > b->device_local_bytes ? -1 : 1;
    }
    if (a->orig_index != b->orig_index) return a->orig_index < b->orig_index ? -1 : 1;
    return 0;
}

static uint32_t vk_enumerate_supported_devices(const VkInstDispatch *d, VkDevEntry *out_devs, uint32_t max_out) {
    uint32_t raw_cnt = 0u;
    VkResult res = d->EnumeratePhysicalDevices(d->instance, &raw_cnt, NULL);
    if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || raw_cnt == 0u) return 0u;
    if (raw_cnt > VK_MAX_ENUM_DEVS) raw_cnt = VK_MAX_ENUM_DEVS;

    VkPhysicalDevice raw[VK_MAX_ENUM_DEVS];
    res = d->EnumeratePhysicalDevices(d->instance, &raw_cnt, raw);
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) return 0u;

    int allow_cpu = parse_env_u32("ECCP131_VULKAN_ALLOW_CPU", 0u, 0u, 1u) != 0u;
    uint32_t found = 0u;

    for (uint32_t i = 0; i < raw_cnt && found < max_out; i++) {
        VkPhysicalDeviceProperties props;
        memset(&props, 0, sizeof(props));
        d->GetPhysicalDeviceProperties(raw[i], &props);

        if (props.apiVersion < VK_MAKE_VERSION(1, 1, 0)) continue;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !allow_cpu) continue;
        if (LIM_MAX_PUSH_CONSTANTS_SIZE(props.limits) < 128u) continue;
        if (LIM_MAX_PER_STAGE_SSBOS(props.limits) < VK_NUM_BINDINGS) continue;
        if (LIM_MAX_DESCRIPTOR_SET_SSBOS(props.limits) < VK_NUM_BINDINGS) continue;
        if (LIM_MAX_COMPUTE_SHMEM(props.limits) < 4096u) continue;
        if (LIM_MAX_COMPUTE_WG_INVOCATIONS(props.limits) < 64u) continue;
        if (LIM_MAX_COMPUTE_WG_SIZE_X(props.limits) < 64u) continue;

        VkPhysicalDeviceFeatures feats;
        memset(&feats, 0, sizeof(feats));
        d->GetPhysicalDeviceFeatures(raw[i], &feats);
        if (feats.features[FEAT_SHADER_INT64_IDX] == VK_FALSE) continue;

        /* Verify subgroup basic + vote support (core Vulkan 1.1) */
        VkPhysicalDeviceSubgroupProperties sub;
        memset(&sub, 0, sizeof(sub));
        sub.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        if (d->GetPhysicalDeviceProperties2) {
            VkPhysicalDeviceProperties2 p2;
            memset(&p2, 0, sizeof(p2));
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &sub;
            d->GetPhysicalDeviceProperties2(raw[i], &p2);
        }
        if (sub.subgroupSize == 0u) continue;
        if ((sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0u) continue;
        const VkFlags req_sub_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT;
        if ((sub.supportedOperations & req_sub_ops) != req_sub_ops) continue;

        /* Prefer a dedicated async compute queue (COMPUTE && !GRAPHICS) so Windows desktop DWM
         * stays responsive and WDDM TDR pressure is reduced; fall back to any COMPUTE queue. */
        uint32_t qf_cnt = 0u;
        d->GetPhysicalDeviceQueueFamilyProperties(raw[i], &qf_cnt, NULL);
        if (qf_cnt == 0u) continue;
        if (qf_cnt > 32u) qf_cnt = 32u;
        VkQueueFamilyProperties qfs[32];
        d->GetPhysicalDeviceQueueFamilyProperties(raw[i], &qf_cnt, qfs);
        uint32_t compute_qf = UINT32_MAX;
        for (uint32_t q = 0; q < qf_cnt; q++) {
            if (qfs[q].queueCount > 0u &&
                (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u &&
                (qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) {
                compute_qf = q;
                break;
            }
        }
        if (compute_qf == UINT32_MAX) {
            for (uint32_t q = 0; q < qf_cnt; q++) {
                if (qfs[q].queueCount > 0u && (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
                    compute_qf = q;
                    break;
                }
            }
        }
        if (compute_qf == UINT32_MAX) continue;

        VkPhysicalDeviceMemoryProperties mp;
        memset(&mp, 0, sizeof(mp));
        d->GetPhysicalDeviceMemoryProperties(raw[i], &mp);
        uint64_t vram = 0ULL;
        for (uint32_t h = 0; h < mp.memoryHeapCount && h < 16u; h++) {
            if ((mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
                vram += (uint64_t)mp.memoryHeaps[h].size;
            }
        }

        int has_port_sub = 0;
        if (d->EnumerateDeviceExtensionProperties) {
            uint32_t de_cnt = 0u;
            VkResult de0 = d->EnumerateDeviceExtensionProperties(raw[i], NULL, &de_cnt, NULL);
            if ((de0 == VK_SUCCESS || de0 == VK_INCOMPLETE) && de_cnt > 0u) {
                if (de_cnt > 4096u) de_cnt = 4096u;
                VkExtensionProperties *dexts = (VkExtensionProperties *)calloc(de_cnt, sizeof(VkExtensionProperties));
                if (dexts) {
                    VkResult de1 = d->EnumerateDeviceExtensionProperties(raw[i], NULL, &de_cnt, dexts);
                    if (de1 == VK_SUCCESS || de1 == VK_INCOMPLETE) {
                        for (uint32_t e = 0; e < de_cnt; e++) {
                            if (strcmp(dexts[e].extensionName, "VK_KHR_portability_subset") == 0) {
                                has_port_sub = 1;
                                break;
                            }
                        }
                    }
                    free(dexts);
                }
            }
        }

        VkDevEntry *ent = &out_devs[found++];
        ent->phys = raw[i];
        ent->props = props;
        ent->subgroup = sub;
        ent->mem_props = mp;
        ent->compute_qfamily = compute_qf;
        ent->device_local_bytes = vram;
        ent->orig_index = i;
        ent->sort_rank = vk_dev_type_rank(props.deviceType);
        ent->has_portability_subset = has_port_sub;
    }

    if (found > 1u) {
        qsort(out_devs, found, sizeof(VkDevEntry), vk_dev_cmp);
    }

    /* When at least one discrete GPU is present (e.g. Ryzen desktop iGPU + RX 7900 XTX),
     * exclude secondary integrated GPUs by default so `--gpus all` does not peg a tiny
     * display iGPU or fail the node on iGPU TDR. APU-only PCs (e.g. RX Vega 11) keep running. */
    int include_igpu = parse_env_u32("ECCP131_VULKAN_INCLUDE_IGPU", 0u, 0u, 1u) != 0u;
    if (!include_igpu && found > 1u && out_devs[0].props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
        uint32_t kept = 0u;
        for (uint32_t i = 0; i < found; i++) {
            if (out_devs[i].props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
                if (kept != i) out_devs[kept] = out_devs[i];
                kept++;
            }
        }
        found = kept;
    }
    return found;
}

static uint32_t vk_compute_rec_threads(const VkDevEntry *ent) {
    uint32_t def_thr = 16384u;
    if (ent) {
        uint64_t vram_gb = ent->device_local_bytes / (1024ULL * 1024ULL * 1024ULL);
        if (ent->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            def_thr = 512u;
        } else if (ent->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            def_thr = (vram_gb >= 8ULL) ? 32768u : 16384u;
        } else if (ent->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            /* Modest default for desktop APUs (e.g. Radeon RX Vega 11); scales up for large unified memory */
            def_thr = (vram_gb >= 8ULL) ? 32768u : ((vram_gb >= 4ULL) ? 8192u : 4096u);
        } else {
            def_thr = 8192u;
        }
    }
    return parse_env_u32("ECCP131_VULKAN_THREADS", def_thr, 32u, 1048576u);
}

static uint32_t vk_compute_rec_batch(const VkDevEntry *ent) {
    uint32_t def_b = 16u;
    if (ent) {
        uint64_t vram_gb = ent->device_local_bytes / (1024ULL * 1024ULL * 1024ULL);
        if (ent->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            def_b = 8u;
        } else if (ent->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            def_b = (vram_gb >= 12ULL) ? 32u : 24u;
        } else if (ent->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            def_b = (vram_gb >= 8ULL) ? 32u : ((vram_gb >= 4ULL) ? 24u : 16u);
        }
    }
    return parse_env_u32("ECCP131_VULKAN_BATCH", def_b, 1u, 64u);
}

/* ==========================================================================
 * VULKAN BUFFER & CONTEXT STRUCTURES
 * ========================================================================== */

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    VkDeviceSize   size;
    void          *mapped;
} VkBufObj;

typedef struct {
    VkInstDispatch inst;
    int device_id;
    VkPhysicalDevice phys;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkPhysicalDeviceType device_type;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfamily;

    /* Device dispatch table */
    PFN_vkDestroyDevice              DestroyDevice;
    PFN_vkGetDeviceQueue             GetDeviceQueue;
    PFN_vkCreateBuffer               CreateBuffer;
    PFN_vkDestroyBuffer              DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory             AllocateMemory;
    PFN_vkFreeMemory                 FreeMemory;
    PFN_vkBindBufferMemory           BindBufferMemory;
    PFN_vkMapMemory                  MapMemory;
    PFN_vkUnmapMemory                UnmapMemory;
    PFN_vkCreateShaderModule         CreateShaderModule;
    PFN_vkDestroyShaderModule        DestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout  CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout       CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout      DestroyPipelineLayout;
    PFN_vkCreateComputePipelines     CreateComputePipelines;
    PFN_vkDestroyPipeline            DestroyPipeline;
    PFN_vkCreateDescriptorPool       CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool      DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets     AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets       UpdateDescriptorSets;
    PFN_vkCreateCommandPool          CreateCommandPool;
    PFN_vkDestroyCommandPool         DestroyCommandPool;
    PFN_vkAllocateCommandBuffers     AllocateCommandBuffers;
    PFN_vkResetCommandBuffer         ResetCommandBuffer;
    PFN_vkBeginCommandBuffer         BeginCommandBuffer;
    PFN_vkEndCommandBuffer           EndCommandBuffer;
    PFN_vkCmdBindPipeline            CmdBindPipeline;
    PFN_vkCmdBindDescriptorSets      CmdBindDescriptorSets;
    PFN_vkCmdPushConstants           CmdPushConstants;
    PFN_vkCmdDispatch                CmdDispatch;
    PFN_vkCmdPipelineBarrier         CmdPipelineBarrier;
    PFN_vkCmdCopyBuffer              CmdCopyBuffer;
    PFN_vkCmdFillBuffer              CmdFillBuffer;
    PFN_vkCreateFence                CreateFence;
    PFN_vkDestroyFence               DestroyFence;
    PFN_vkResetFences                ResetFences;
    PFN_vkWaitForFences              WaitForFences;
    PFN_vkQueueSubmit                QueueSubmit;
    PFN_vkDeviceWaitIdle             DeviceWaitIdle;

    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl_walk;
    VkPipelineLayout pl_init;
    VkDescriptorPool dpool;
    VkDescriptorSet dset;
    VkCommandPool cpool;
    VkCommandBuffer cbuf;
    VkFence fence;

    VkPipeline pso_walk_fast;
    VkPipeline pso_walk_snap;
    VkPipeline pso_escape;
    VkPipeline pso_catchup;
    VkPipeline pso_init;

    /* Device-local GPU buffers */
    VkBufObj buf_table;
    VkBufObj buf_x_lo;
    VkBufObj buf_y_lo;
    VkBufObj buf_xy4;
    VkBufObj buf_t;
    VkBufObj buf_steps;
    VkBufObj buf_snap;
    VkBufObj buf_pref_lo;
    VkBufObj buf_pref_hi;
    VkBufObj buf_events;
    VkBufObj buf_cycles;
    VkBufObj buf_counters;
    VkBufObj buf_tg_steps;
    VkBufObj buf_init_reqs;

    /* Host-visible mapped staging & small counter readback buffers */
    VkBufObj buf_staging;
    VkBufObj buf_cnt_read;

    /* Host-side event buffer returned by eccp131_vulkan_events_ptr() */
    EccP131Event *host_events;
    uint64_t     *host_tg_steps;

    EccP131Params params;
    size_t   total_walks;
    uint32_t wg_size;
    uint32_t helper_wg_size;
    uint32_t max_wg_count_x;
    uint32_t walk_grid_wgs;
    uint32_t tg_steps_len;
    size_t   init_chunk_cap;
    uint32_t max_steps_per_cb;

    uint8_t *slot_active;
    uint8_t *dup_scratch;
    size_t   active_count;
    int      slot_active_valid;
    int      slots_aligned;
    int      has_active_slots;
    uint32_t aligned_phase;
    uint64_t total_cycle_escapes;
    int      poisoned;
    char     device_name[128];
} EccP131VulkanContext;

typedef struct {
    uint32_t idx;
    int      tier;
    uint64_t heap_size;
} VkMemCand;

static int vk_mem_cand_cmp(const void *pa, const void *pb) {
    const VkMemCand *a = (const VkMemCand *)pa;
    const VkMemCand *b = (const VkMemCand *)pb;
    if (a->tier != b->tier) return a->tier < b->tier ? -1 : 1;
    if (a->heap_size != b->heap_size) return a->heap_size > b->heap_size ? -1 : 1;
    return a->idx < b->idx ? -1 : (a->idx > b->idx ? 1 : 0);
}

static uint32_t vk_rank_memory_types(
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t type_bits,
    int host_mapped,
    VkMemCand *out_cands
) {
    uint32_t n = 0u;
    for (uint32_t i = 0; i < mp->memoryTypeCount && i < 32u; i++) {
        if ((type_bits & (1u << i)) == 0u) continue;
        VkFlags pf = mp->memoryTypes[i].propertyFlags;
        uint32_t hidx = mp->memoryTypes[i].heapIndex;
        uint64_t hsz = (hidx < mp->memoryHeapCount && hidx < 16u) ? (uint64_t)mp->memoryHeaps[hidx].size : 0ULL;
        int tier = -1;
        if (host_mapped) {
            const VkFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if ((pf & req) != req) continue;
            int is_cached = (pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u;
            int is_devloc = (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
            /* Prefer host-cached system RAM (avoids tiny 256 MiB uncached BAR for staging/readback) */
            if (is_cached && !is_devloc) tier = 0;
            else if (is_cached)          tier = 1;
            else if (!is_devloc)         tier = 2;
            else                         tier = 3;
        } else {
            int is_devloc = (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u;
            int is_hostv  = (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u;
            /* Prefer pure VRAM (avoids exhausting 256 MiB non-ReBAR BAR), then any DEVICE_LOCAL,
             * then GTT system RAM fallback on OOM (crucial for 512 MiB BIOS UMA RX Vega 11 APUs). */
            if (is_devloc && !is_hostv) tier = 0;
            else if (is_devloc)         tier = 1;
            else                        tier = 2;
        }
        out_cands[n].idx = i;
        out_cands[n].tier = tier;
        out_cands[n].heap_size = hsz;
        n++;
    }
    if (n > 1u) {
        qsort(out_cands, n, sizeof(VkMemCand), vk_mem_cand_cmp);
    }
    return n;
}

static void vk_destroy_buf(EccP131VulkanContext *ctx, VkBufObj *b) {
    if (!ctx || !ctx->dev) return;
    if (b->mapped && b->mem != VK_NULL_HANDLE) {
        ctx->UnmapMemory(ctx->dev, b->mem);
        b->mapped = NULL;
    }
    if (b->buf != VK_NULL_HANDLE) {
        ctx->DestroyBuffer(ctx->dev, b->buf, NULL);
        b->buf = VK_NULL_HANDLE;
    }
    if (b->mem != VK_NULL_HANDLE) {
        ctx->FreeMemory(ctx->dev, b->mem, NULL);
        b->mem = VK_NULL_HANDLE;
    }
    b->size = 0;
}

static int vk_create_buf(
    EccP131VulkanContext *ctx,
    VkBufObj *b,
    VkDeviceSize size,
    VkFlags usage,
    int map_persist
) {
    memset(b, 0, sizeof(*b));
    if (size == 0) size = 16;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (ctx->CreateBuffer(ctx->dev, &bci, NULL, &b->buf) != VK_SUCCESS) {
        return -1;
    }
    VkMemoryRequirements mr;
    memset(&mr, 0, sizeof(mr));
    ctx->GetBufferMemoryRequirements(ctx->dev, b->buf, &mr);

    VkMemCand cands[32];
    uint32_t n_cands = vk_rank_memory_types(&ctx->mem_props, mr.memoryTypeBits, map_persist, cands);
    int alloc_ok = 0;
    for (uint32_t i = 0; i < n_cands; i++) {
        VkMemoryAllocateInfo mai;
        memset(&mai, 0, sizeof(mai));
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = cands[i].idx;
        if (ctx->AllocateMemory(ctx->dev, &mai, NULL, &b->mem) == VK_SUCCESS && b->mem != VK_NULL_HANDLE) {
            alloc_ok = 1;
            break;
        }
    }
    if (!alloc_ok) {
        vk_destroy_buf(ctx, b);
        return -1;
    }
    if (ctx->BindBufferMemory(ctx->dev, b->buf, b->mem, 0) != VK_SUCCESS) {
        vk_destroy_buf(ctx, b);
        return -1;
    }
    if (map_persist) {
        if (ctx->MapMemory(ctx->dev, b->mem, 0, size, 0u, &b->mapped) != VK_SUCCESS || !b->mapped) {
            vk_destroy_buf(ctx, b);
            return -1;
        }
    }
    b->size = size;
    return 0;
}

static int vk_begin_cb(EccP131VulkanContext *ctx) {
    if (ctx->ResetCommandBuffer(ctx->cbuf, 0u) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return ctx->BeginCommandBuffer(ctx->cbuf, &bi) == VK_SUCCESS ? 0 : -1;
}

static int vk_submit_and_wait(EccP131VulkanContext *ctx) {
    if (ctx->EndCommandBuffer(ctx->cbuf) != VK_SUCCESS) return -1;
    if (ctx->ResetFences(ctx->dev, 1u, &ctx->fence) != VK_SUCCESS) return -1;

    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &ctx->cbuf;

    if (ctx->QueueSubmit(ctx->queue, 1u, &si, ctx->fence) != VK_SUCCESS) return -1;
    if (ctx->WaitForFences(ctx->dev, 1u, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
    return 0;
}

static void vk_mem_barrier(
    EccP131VulkanContext *ctx,
    VkFlags src_stage, VkFlags dst_stage,
    VkFlags src_access, VkFlags dst_access
) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    ctx->CmdPipelineBarrier(ctx->cbuf, src_stage, dst_stage, 0u, 1u, &mb, 0u, NULL, 0u, NULL);
}

static int vk_upload_chunked(
    EccP131VulkanContext *ctx,
    VkBuffer dst_buf,
    VkDeviceSize dst_offset,
    const void *src_host,
    size_t total_bytes
) {
    const uint8_t *p = (const uint8_t *)src_host;
    size_t off = 0;
    while (off < total_bytes) {
        size_t chunk = total_bytes - off;
        if (chunk > (size_t)ctx->buf_staging.size) chunk = (size_t)ctx->buf_staging.size;
        memcpy(ctx->buf_staging.mapped, p + off, chunk);
        if (vk_begin_cb(ctx) != 0) return -1;
        VkBufferCopy cp = {0, dst_offset + (VkDeviceSize)off, (VkDeviceSize)chunk};
        ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, dst_buf, 1u, &cp);
        if (vk_submit_and_wait(ctx) != 0) return -1;
        off += chunk;
    }
    return 0;
}

static int vk_download_chunked(
    EccP131VulkanContext *ctx,
    void *dst_host,
    VkBuffer src_buf,
    VkDeviceSize src_offset,
    size_t total_bytes
) {
    uint8_t *p = (uint8_t *)dst_host;
    size_t off = 0;
    while (off < total_bytes) {
        size_t chunk = total_bytes - off;
        if (chunk > (size_t)ctx->buf_staging.size) chunk = (size_t)ctx->buf_staging.size;
        if (vk_begin_cb(ctx) != 0) return -1;
        VkBufferCopy cp = {src_offset + (VkDeviceSize)off, 0, (VkDeviceSize)chunk};
        ctx->CmdCopyBuffer(ctx->cbuf, src_buf, ctx->buf_staging.buf, 1u, &cp);
        if (vk_submit_and_wait(ctx) != 0) return -1;
        memcpy(p + off, ctx->buf_staging.mapped, chunk);
        off += chunk;
    }
    return 0;
}

typedef struct {
    uint32_t wg_size;
    uint32_t w;
    uint32_t b;
    uint32_t inv_levels;
    uint32_t sh_pref_slots;
    uint32_t sh_pref_elems;
    uint32_t inv_elems;
    uint32_t use_sh_tbl;
    uint32_t sh_tbl_elems;
} VkWalkSpecData;

static int vk_build_pipeline(
    EccP131VulkanContext *ctx,
    const uint32_t *spv_words,
    size_t spv_bytes,
    VkPipelineLayout layout,
    const VkWalkSpecData *walk_spec,
    uint32_t helper_wg_size,
    VkPipeline *out_pipe
) {
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv_words;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx->CreateShaderModule(ctx->dev, &smci, NULL, &mod) != VK_SUCCESS) {
        return -1;
    }

    uint32_t spec_data[9];
    VkSpecializationMapEntry map[9];
    for (uint32_t i = 0; i < 9u; i++) {
        map[i].constantID = i;
        map[i].offset = i * (uint32_t)sizeof(uint32_t);
        map[i].size = sizeof(uint32_t);
    }
    VkSpecializationInfo spec;
    memset(&spec, 0, sizeof(spec));
    if (walk_spec) {
        spec_data[0] = walk_spec->wg_size;
        spec_data[1] = walk_spec->w;
        spec_data[2] = walk_spec->b;
        spec_data[3] = walk_spec->inv_levels;
        spec_data[4] = walk_spec->sh_pref_slots;
        spec_data[5] = walk_spec->sh_pref_elems;
        spec_data[6] = walk_spec->inv_elems;
        spec_data[7] = walk_spec->use_sh_tbl;
        spec_data[8] = walk_spec->sh_tbl_elems;
        spec.mapEntryCount = 9u;
        spec.dataSize = sizeof(spec_data);
    } else {
        spec_data[0] = helper_wg_size;
        spec.mapEntryCount = 1u;
        spec.dataSize = sizeof(uint32_t);
    }
    spec.pMapEntries = map;
    spec.pData = spec_data;

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = &spec;
    cpci.layout = layout;
    cpci.basePipelineIndex = -1;

    VkResult r = ctx->CreateComputePipelines(ctx->dev, VK_NULL_HANDLE, 1u, &cpci, NULL, out_pipe);
    ctx->DestroyShaderModule(ctx->dev, mod, NULL);
    return (r == VK_SUCCESS && *out_pipe != VK_NULL_HANDLE) ? 0 : -1;
}

/* ==========================================================================
 * C ABI EXPORTS
 * ========================================================================== */

ECCP131_API uint32_t eccp131_vulkan_abi_version(void) {
    return ECCP131_VULKAN_ABI_VERSION;
}

ECCP131_API uint64_t eccp131_vulkan_walk_config(void) {
    return ((uint64_t)TABLE_LEN << 32) | ((uint64_t)SNAP_MASK << 8) | (uint64_t)SNAP_WINDOW;
}

ECCP131_API uint32_t eccp131_vulkan_params_size(void) {
    return (uint32_t)sizeof(EccP131Params);
}

ECCP131_API int eccp131_vulkan_device_count(void) {
    VkInstDispatch inst;
    if (vk_create_inst(&inst) != 0) return 0;
    VkDevEntry devs[VK_MAX_ENUM_DEVS];
    uint32_t cnt = vk_enumerate_supported_devices(&inst, devs, VK_MAX_ENUM_DEVS);
    inst.DestroyInstance(inst.instance, NULL);
    return (int)cnt;
}

ECCP131_API int eccp131_vulkan_has_device(void) {
    return eccp131_vulkan_device_count() > 0 ? 1 : 0;
}

ECCP131_API uint32_t eccp131_vulkan_recommended_threads_for_device(int device_id) {
    if (device_id < -1) return 0u;
    VkInstDispatch inst;
    if (vk_create_inst(&inst) != 0) return 0u;
    VkDevEntry devs[VK_MAX_ENUM_DEVS];
    uint32_t cnt = vk_enumerate_supported_devices(&inst, devs, VK_MAX_ENUM_DEVS);
    uint32_t ans = 0u;
    if (cnt > 0u) {
        int dev = (device_id < 0) ? 0 : device_id;
        if (dev >= 0 && (uint32_t)dev < cnt) {
            ans = vk_compute_rec_threads(&devs[dev]);
        }
    }
    inst.DestroyInstance(inst.instance, NULL);
    return ans;
}

ECCP131_API uint32_t eccp131_vulkan_recommended_threads(void) {
    return eccp131_vulkan_recommended_threads_for_device(-1);
}

ECCP131_API uint32_t eccp131_vulkan_recommended_batch_for_device(int device_id) {
    if (device_id < -1) return 0u;
    VkInstDispatch inst;
    if (vk_create_inst(&inst) != 0) return 0u;
    VkDevEntry devs[VK_MAX_ENUM_DEVS];
    uint32_t cnt = vk_enumerate_supported_devices(&inst, devs, VK_MAX_ENUM_DEVS);
    uint32_t ans = 0u;
    if (cnt > 0u) {
        int dev = (device_id < 0) ? 0 : device_id;
        if (dev >= 0 && (uint32_t)dev < cnt) {
            ans = vk_compute_rec_batch(&devs[dev]);
        }
    }
    inst.DestroyInstance(inst.instance, NULL);
    return ans;
}

ECCP131_API uint32_t eccp131_vulkan_recommended_batch(void) {
    return eccp131_vulkan_recommended_batch_for_device(-1);
}

ECCP131_API void eccp131_vulkan_destroy(void *vctx) {
    if (!vctx) return;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->dev != VK_NULL_HANDLE) {
        if (ctx->DeviceWaitIdle) ctx->DeviceWaitIdle(ctx->dev);
        if (ctx->pso_walk_fast) ctx->DestroyPipeline(ctx->dev, ctx->pso_walk_fast, NULL);
        if (ctx->pso_walk_snap) ctx->DestroyPipeline(ctx->dev, ctx->pso_walk_snap, NULL);
        if (ctx->pso_escape)    ctx->DestroyPipeline(ctx->dev, ctx->pso_escape, NULL);
        if (ctx->pso_catchup)   ctx->DestroyPipeline(ctx->dev, ctx->pso_catchup, NULL);
        if (ctx->pso_init)      ctx->DestroyPipeline(ctx->dev, ctx->pso_init, NULL);
        if (ctx->fence)         ctx->DestroyFence(ctx->dev, ctx->fence, NULL);
        if (ctx->cpool)         ctx->DestroyCommandPool(ctx->dev, ctx->cpool, NULL);
        if (ctx->dpool)         ctx->DestroyDescriptorPool(ctx->dev, ctx->dpool, NULL);
        if (ctx->pl_walk)       ctx->DestroyPipelineLayout(ctx->dev, ctx->pl_walk, NULL);
        if (ctx->pl_init)       ctx->DestroyPipelineLayout(ctx->dev, ctx->pl_init, NULL);
        if (ctx->dsl)           ctx->DestroyDescriptorSetLayout(ctx->dev, ctx->dsl, NULL);

        vk_destroy_buf(ctx, &ctx->buf_table);
        vk_destroy_buf(ctx, &ctx->buf_x_lo);
        vk_destroy_buf(ctx, &ctx->buf_y_lo);
        vk_destroy_buf(ctx, &ctx->buf_xy4);
        vk_destroy_buf(ctx, &ctx->buf_t);
        vk_destroy_buf(ctx, &ctx->buf_steps);
        vk_destroy_buf(ctx, &ctx->buf_snap);
        vk_destroy_buf(ctx, &ctx->buf_pref_lo);
        vk_destroy_buf(ctx, &ctx->buf_pref_hi);
        vk_destroy_buf(ctx, &ctx->buf_events);
        vk_destroy_buf(ctx, &ctx->buf_cycles);
        vk_destroy_buf(ctx, &ctx->buf_counters);
        vk_destroy_buf(ctx, &ctx->buf_tg_steps);
        vk_destroy_buf(ctx, &ctx->buf_init_reqs);
        vk_destroy_buf(ctx, &ctx->buf_staging);
        vk_destroy_buf(ctx, &ctx->buf_cnt_read);

        if (ctx->DestroyDevice) ctx->DestroyDevice(ctx->dev, NULL);
    }
    if (ctx->inst.instance != VK_NULL_HANDLE && ctx->inst.DestroyInstance) {
        ctx->inst.DestroyInstance(ctx->inst.instance, NULL);
    }
    free(ctx->host_events);
    free(ctx->host_tg_steps);
    free(ctx->slot_active);
    free(ctx->dup_scratch);
    free(ctx);
}

#define LOAD_DEV_FN(ctx, name) do { \
    (ctx)->name = (PFN_vk##name)(ctx)->inst.GetDeviceProcAddr((ctx)->dev, "vk" #name); \
    if (!(ctx)->name) { fprintf(stderr, "[eccp131_vulkan] missing vk%s\n", #name); eccp131_vulkan_destroy(ctx); return NULL; } \
} while (0)

ECCP131_API void *eccp131_vulkan_create_on_device(
    const EccP131Params *params,
    const TableEntry131 *table,
    int device_id
) {
    if (!params || !table ||
        params->w < 1u || params->w > 63u ||
        params->dp_mask != ((1ULL << params->w) - 1ULL) ||
        params->max_len == 0ULL ||
        params->num_threads == 0u || params->batch_per_thread == 0u ||
        params->batch_per_thread > (uint32_t)INT32_MAX ||
        params->max_events == 0u) {
        fprintf(stderr, "[eccp131_vulkan] invalid create parameters\n");
        return NULL;
    }
    for (uint32_t i = 0; i < TABLE_LEN; i++) {
        if (!host_u140_lt_p(&table[i].rx_m) || !host_u140_lt_p(&table[i].ry_m)) {
            fprintf(stderr, "[eccp131_vulkan] noncanonical walk table entry\n");
            return NULL;
        }
    }

    uint64_t total_walks_u64 = (uint64_t)params->num_threads * (uint64_t)params->batch_per_thread;
    uint64_t max_ev_cap = (uint64_t)(SIZE_MAX / sizeof(EccP131Event));
    if (total_walks_u64 == 0 ||
        total_walks_u64 > (uint64_t)INT32_MAX ||
        total_walks_u64 > (uint64_t)(SIZE_MAX / sizeof(uvec4_t)) ||
        total_walks_u64 > (uint64_t)(SIZE_MAX / sizeof(CycleItem131)) ||
        (uint64_t)params->max_events > max_ev_cap) {
        fprintf(stderr, "[eccp131_vulkan] allocation size overflow\n");
        return NULL;
    }

    EccP131VulkanContext *ctx = (EccP131VulkanContext *)calloc(1, sizeof(EccP131VulkanContext));
    if (!ctx) return NULL;

    if (vk_create_inst(&ctx->inst) != 0) {
        fprintf(stderr, "[eccp131_vulkan] failed to initialize Vulkan 1.1 loader/instance\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    VkDevEntry devs[VK_MAX_ENUM_DEVS];
    uint32_t dev_cnt = vk_enumerate_supported_devices(&ctx->inst, devs, VK_MAX_ENUM_DEVS);
    if (dev_cnt == 0u) {
        fprintf(stderr, "[eccp131_vulkan] no supported Vulkan 1.1 compute GPU found\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }
    if (device_id < -1 || (device_id >= 0 && (uint32_t)device_id >= dev_cnt)) {
        fprintf(stderr, "[eccp131_vulkan] invalid Vulkan device_id=%d (count=%u)\n", device_id, dev_cnt);
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    int dev_idx = (device_id < 0) ? 0 : device_id;
    const VkDevEntry *ent = &devs[dev_idx];
    ctx->device_id = dev_idx;
    ctx->phys = ent->phys;
    ctx->mem_props = ent->mem_props;
    ctx->device_type = ent->props.deviceType;
    ctx->qfamily = ent->compute_qfamily;
    ctx->params = *params;
    ctx->total_walks = (size_t)total_walks_u64;
    ctx->slots_aligned = 1;
    ctx->has_active_slots = 0;
    ctx->aligned_phase = 0u;
    ctx->slot_active_valid = 1;
    ctx->active_count = 0;
    snprintf(ctx->device_name, sizeof(ctx->device_name), "%s",
             ent->props.deviceName[0] ? ent->props.deviceName : "Vulkan GPU");

    /* Choose workgroup size, cooperative inversion levels (M = 1 << inv_levels), and shared LDS
     * prefix slots aligned to subgroupSize and bounded by maxComputeSharedMemorySize:
     *   - Wave32 (AMD RDNA, Apple MoltenVK, NVIDIA) / sub<=32 (Intel Arc, Lavapipe):
     *       wg_size = 128, inv_levels = 2 (M=4, 2.56 KiB tree), default sh_pref = 6 (15.36 KiB)
     *   - Wave64 (AMD GCN 5 / Radeon RX Vega 11):
     *       wg_size = 128, inv_levels = 1 (M=2, 2.56 KiB tree), default sh_pref = 6 (15.36 KiB) */
    uint32_t sub_sz = ent->subgroup.subgroupSize;
    if (sub_sz == 0u) sub_sz = 32u;
    uint32_t max_wg = LIM_MAX_COMPUTE_WG_INVOCATIONS(ent->props.limits);
    uint32_t max_wg_x = LIM_MAX_COMPUTE_WG_SIZE_X(ent->props.limits);
    if (max_wg_x < max_wg) max_wg = max_wg_x;
    if (max_wg > 256u) max_wg = 256u; /* sh_steps[256] bound */

    uint32_t base_inv_w = (sub_sz >= 32u) ? sub_sz : 32u;
    if (base_inv_w > sub_sz && (base_inv_w % sub_sz) != 0u) {
        base_inv_w = ((base_inv_w + sub_sz - 1u) / sub_sz) * sub_sz;
    }
    uint32_t def_wg = (128u <= max_wg && 128u >= base_inv_w && (128u % base_inv_w) == 0u)
        ? 128u
        : ((base_inv_w * 2u <= max_wg) ? (base_inv_w * 2u) : base_inv_w);
    uint32_t wg = parse_env_u32("ECCP131_VULKAN_WG_SIZE", def_wg, 32u, 256u);
    if (wg < sub_sz && sub_sz <= max_wg) wg = sub_sz;
    if (wg > max_wg) wg = max_wg;
    if (wg > sub_sz && sub_sz > 0u) wg = (wg / sub_sz) * sub_sz;
    if (wg == 0u) wg = (sub_sz <= max_wg) ? sub_sz : max_wg;
    if (wg == 0u) {
        fprintf(stderr, "[eccp131_vulkan] invalid workgroup size\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    uint32_t def_inv_lvl = (wg >= base_inv_w * 4u) ? 2u : ((wg >= base_inv_w * 2u) ? 1u : 0u);
    uint32_t inv_levels = parse_env_u32("ECCP131_VULKAN_INV_LEVELS", def_inv_lvl, 0u, 3u);
    while (inv_levels > 0u) {
        uint32_t m_fac = 1u << inv_levels;
        if (wg >= sub_sz * m_fac && (wg % (sub_sz * m_fac)) == 0u) {
            break;
        }
        inv_levels--;
    }

    uint32_t max_shmem = LIM_MAX_COMPUTE_SHMEM(ent->props.limits);
    uint32_t use_sh_tbl = parse_env_u32("ECCP131_VULKAN_SH_TBL", 0u, 0u, 1u);
    uint32_t def_sh_pref = (ctx->device_type == VK_PHYSICAL_DEVICE_TYPE_CPU)
        ? 0u
        : ((wg <= 64u) ? 8u : ((wg <= 128u) ? 6u : 4u));
    uint32_t cap_sh_pref = parse_env_u32("ECCP131_VULKAN_MAX_SH_PREF", def_sh_pref, 0u, 64u);
    uint32_t need_pref_slots = (params->batch_per_thread > 1u) ? (params->batch_per_thread - 1u) : 0u;
    uint32_t sh_pref_slots = (need_pref_slots < cap_sh_pref) ? need_pref_slots : cap_sh_pref;

    /* Clamp shared-memory staging strictly within maxComputeSharedMemorySize (with 256 B slack) */
    for (;;) {
        uint32_t inv_e = (inv_levels > 0u) ? wg : 1u;
        uint32_t pref_e = (sh_pref_slots > 0u) ? (sh_pref_slots * wg) : 1u;
        uint32_t tbl_e = (use_sh_tbl != 0u) ? TABLE_LEN : 1u;
        uint64_t est = 256ULL * 8ULL + (uint64_t)inv_e * 20ULL + 8ULL +
                       (uint64_t)pref_e * 20ULL + (uint64_t)tbl_e * 40ULL + 256ULL;
        if (est <= (uint64_t)max_shmem) break;
        if (sh_pref_slots > 0u) {
            sh_pref_slots--;
        } else if (use_sh_tbl != 0u) {
            use_sh_tbl = 0u;
        } else if (inv_levels > 0u) {
            inv_levels--;
        } else {
            break;
        }
    }

    VkWalkSpecData walk_spec;
    walk_spec.wg_size       = wg;
    walk_spec.w             = params->w;
    walk_spec.b             = params->batch_per_thread;
    walk_spec.inv_levels    = inv_levels;
    walk_spec.sh_pref_slots = sh_pref_slots;
    walk_spec.sh_pref_elems = (sh_pref_slots > 0u) ? (sh_pref_slots * wg) : 1u;
    walk_spec.inv_elems     = (inv_levels > 0u) ? wg : 1u;
    walk_spec.use_sh_tbl    = use_sh_tbl;
    walk_spec.sh_tbl_elems  = (use_sh_tbl != 0u) ? TABLE_LEN : 1u;

    ctx->wg_size = wg;
    ctx->helper_wg_size = (CATCHUP_WG_SIZE <= max_wg) ? CATCHUP_WG_SIZE : max_wg;
    ctx->max_wg_count_x = LIM_MAX_COMPUTE_WG_COUNT_X(ent->props.limits);
    if (ctx->max_wg_count_x == 0u) ctx->max_wg_count_x = 65535u;
    ctx->walk_grid_wgs = (params->num_threads + wg - 1u) / wg;
    if (ctx->walk_grid_wgs > ctx->max_wg_count_x) {
        fprintf(stderr, "[eccp131_vulkan] walk grid %u exceeds device maxComputeWorkGroupCount[0] (%u)\n",
                ctx->walk_grid_wgs, ctx->max_wg_count_x);
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }
    ctx->tg_steps_len = ctx->walk_grid_wgs > CATCHUP_WGS ? ctx->walk_grid_wgs : CATCHUP_WGS;

    /* Check storage buffer sizes against maxStorageBufferRange */
    size_t n = ctx->total_walks;
    uint32_t global_pref_slots = (need_pref_slots > sh_pref_slots) ? (need_pref_slots - sh_pref_slots) : 0u;
    uint64_t need_pref = (global_pref_slots > 0u)
        ? (uint64_t)global_pref_slots * (uint64_t)params->num_threads
        : 1ULL;
    uint64_t max_ssbo = (uint64_t)LIM_MAX_STORAGE_BUFFER_RANGE(ent->props.limits);
    uint64_t x_lo_bytes   = (uint64_t)n * sizeof(uvec4_t);
    uint64_t pref_lo_bytes = need_pref * sizeof(uvec4_t);
    uint64_t pref_hi_bytes = need_pref * sizeof(uint32_t);
    uint64_t events_bytes = (uint64_t)params->max_events * sizeof(EccP131Event);
    if (max_ssbo > 0ULL &&
        (x_lo_bytes > max_ssbo || pref_lo_bytes > max_ssbo || events_bytes > max_ssbo)) {
        fprintf(stderr, "[eccp131_vulkan] requested buffer size exceeds device maxStorageBufferRange (%llu B)\n",
                (unsigned long long)max_ssbo);
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    /* Create logical VkDevice with shaderInt64 enabled */
    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->qfamily;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &q_prio;

    VkPhysicalDeviceFeatures enabled_feats;
    memset(&enabled_feats, 0, sizeof(enabled_feats));
    enabled_feats.features[FEAT_SHADER_INT64_IDX] = VK_TRUE;

    const char *dev_exts[1] = {"VK_KHR_portability_subset"};
    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.pEnabledFeatures = &enabled_feats;
    if (ent->has_portability_subset) {
        dci.enabledExtensionCount = 1u;
        dci.ppEnabledExtensionNames = dev_exts;
    }

    if (ctx->inst.CreateDevice(ctx->phys, &dci, NULL, &ctx->dev) != VK_SUCCESS || ctx->dev == VK_NULL_HANDLE) {
        fprintf(stderr, "[eccp131_vulkan] vkCreateDevice failed on %s\n", ctx->device_name);
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    LOAD_DEV_FN(ctx, DestroyDevice);
    LOAD_DEV_FN(ctx, GetDeviceQueue);
    LOAD_DEV_FN(ctx, CreateBuffer);
    LOAD_DEV_FN(ctx, DestroyBuffer);
    LOAD_DEV_FN(ctx, GetBufferMemoryRequirements);
    LOAD_DEV_FN(ctx, AllocateMemory);
    LOAD_DEV_FN(ctx, FreeMemory);
    LOAD_DEV_FN(ctx, BindBufferMemory);
    LOAD_DEV_FN(ctx, MapMemory);
    LOAD_DEV_FN(ctx, UnmapMemory);
    LOAD_DEV_FN(ctx, CreateShaderModule);
    LOAD_DEV_FN(ctx, DestroyShaderModule);
    LOAD_DEV_FN(ctx, CreateDescriptorSetLayout);
    LOAD_DEV_FN(ctx, DestroyDescriptorSetLayout);
    LOAD_DEV_FN(ctx, CreatePipelineLayout);
    LOAD_DEV_FN(ctx, DestroyPipelineLayout);
    LOAD_DEV_FN(ctx, CreateComputePipelines);
    LOAD_DEV_FN(ctx, DestroyPipeline);
    LOAD_DEV_FN(ctx, CreateDescriptorPool);
    LOAD_DEV_FN(ctx, DestroyDescriptorPool);
    LOAD_DEV_FN(ctx, AllocateDescriptorSets);
    LOAD_DEV_FN(ctx, UpdateDescriptorSets);
    LOAD_DEV_FN(ctx, CreateCommandPool);
    LOAD_DEV_FN(ctx, DestroyCommandPool);
    LOAD_DEV_FN(ctx, AllocateCommandBuffers);
    LOAD_DEV_FN(ctx, ResetCommandBuffer);
    LOAD_DEV_FN(ctx, BeginCommandBuffer);
    LOAD_DEV_FN(ctx, EndCommandBuffer);
    LOAD_DEV_FN(ctx, CmdBindPipeline);
    LOAD_DEV_FN(ctx, CmdBindDescriptorSets);
    LOAD_DEV_FN(ctx, CmdPushConstants);
    LOAD_DEV_FN(ctx, CmdDispatch);
    LOAD_DEV_FN(ctx, CmdPipelineBarrier);
    LOAD_DEV_FN(ctx, CmdCopyBuffer);
    LOAD_DEV_FN(ctx, CmdFillBuffer);
    LOAD_DEV_FN(ctx, CreateFence);
    LOAD_DEV_FN(ctx, DestroyFence);
    LOAD_DEV_FN(ctx, ResetFences);
    LOAD_DEV_FN(ctx, WaitForFences);
    LOAD_DEV_FN(ctx, QueueSubmit);
    LOAD_DEV_FN(ctx, DeviceWaitIdle);

    ctx->GetDeviceQueue(ctx->dev, ctx->qfamily, 0u, &ctx->queue);

    /* Watchdog-safe per-CB step budget (weighted for Pornin XGCD inversion amortization at small B;
     * keeps every dispatch well below Windows' 2.0s WDDM TDR limit on RX Vega 11 / iGPUs). */
    uint64_t vram_gb = ent->device_local_bytes / (1024ULL * 1024ULL * 1024ULL);
    uint64_t def_budget = (ctx->device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        ? DEFAULT_CB_BUDGET_DISCRETE
        : ((ctx->device_type == VK_PHYSICAL_DEVICE_TYPE_CPU)
            ? DEFAULT_CB_BUDGET_CPU
            : ((vram_gb >= 8ULL) ? DEFAULT_CB_BUDGET_INTEGRATED_LARGE : DEFAULT_CB_BUDGET_INTEGRATED));
    uint64_t cb_budget = parse_env_u64("ECCP131_VULKAN_CB_STEPS", def_budget, 65536ULL, 1000000000ULL);
    uint64_t inv_w_per_thr = (inv_levels < 3u) ? (8ULL >> inv_levels) : 1ULL;
    uint64_t eff_n = (uint64_t)n + inv_w_per_thr * (uint64_t)params->num_threads;
    uint64_t per_cb = cb_budget / eff_n;
    if (per_cb < 1ULL) per_cb = 1ULL;
    if (per_cb > 1024ULL) per_cb = 1024ULL;
    ctx->max_steps_per_cb = (uint32_t)per_cb;

    size_t max_init_chunk = (ctx->device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        ? INIT_CHUNK_DISCRETE
        : ((ctx->device_type == VK_PHYSICAL_DEVICE_TYPE_CPU)
            ? INIT_CHUNK_CPU
            : INIT_CHUNK_INTEGRATED);
    ctx->init_chunk_cap = n < max_init_chunk ? n : max_init_chunk;
    size_t staging_bytes = ctx->init_chunk_cap * sizeof(SlotInitReq131);
    if (staging_bytes < 65536u) staging_bytes = 65536u;
    if (staging_bytes > 4u * 1024u * 1024u) staging_bytes = 4u * 1024u * 1024u;

    /* Allocate GPU device-local buffers + host-visible staging/readback buffers */
    const VkFlags dl_rw = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkFlags dl_wo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkFlags dl_ro = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    if (vk_create_buf(ctx, &ctx->buf_table,     sizeof(DeviceTable131), dl_wo, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_x_lo,      x_lo_bytes,             dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_y_lo,      x_lo_bytes,             dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_xy4,       (VkDeviceSize)n * 8u,   dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_t,         (VkDeviceSize)n * 8u,   dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_steps,     (VkDeviceSize)n * 8u,   dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_snap,      (VkDeviceSize)n * 8u,   dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_pref_lo,   pref_lo_bytes,          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_pref_hi,   pref_hi_bytes,          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_events,    events_bytes,           dl_ro, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_cycles,    (VkDeviceSize)n * sizeof(CycleItem131), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_counters,  sizeof(VulkanRunCounters), dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_tg_steps,  (VkDeviceSize)ctx->tg_steps_len * sizeof(uint64_t), dl_rw, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_init_reqs, (VkDeviceSize)ctx->init_chunk_cap * sizeof(SlotInitReq131), dl_wo, 0) != 0 ||
        vk_create_buf(ctx, &ctx->buf_staging,   (VkDeviceSize)staging_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) != 0 ||
        vk_create_buf(ctx, &ctx->buf_cnt_read,  256u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) != 0) {
        fprintf(stderr, "[eccp131_vulkan] GPU buffer allocation failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    ctx->host_events   = (EccP131Event *)calloc((size_t)params->max_events, sizeof(EccP131Event));
    ctx->host_tg_steps = (uint64_t *)calloc((size_t)ctx->tg_steps_len, sizeof(uint64_t));
    ctx->slot_active   = (uint8_t *)calloc(n, sizeof(uint8_t));
    ctx->dup_scratch   = (uint8_t *)calloc(n, sizeof(uint8_t));
    if (!ctx->host_events || !ctx->host_tg_steps || !ctx->slot_active || !ctx->dup_scratch) {
        fprintf(stderr, "[eccp131_vulkan] host buffer allocation failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    /* Unified 14-binding DescriptorSetLayout + PipelineLayouts */
    VkDescriptorSetLayoutBinding bindings[VK_NUM_BINDINGS];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < VK_NUM_BINDINGS; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = VK_NUM_BINDINGS;
    dslci.pBindings = bindings;
    if (ctx->CreateDescriptorSetLayout(ctx->dev, &dslci, NULL, &ctx->dsl) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkCreateDescriptorSetLayout failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    VkPushConstantRange pcr_walk = {VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(VulkanWalkPush)};
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &ctx->dsl;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr_walk;
    if (ctx->CreatePipelineLayout(ctx->dev, &plci, NULL, &ctx->pl_walk) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkCreatePipelineLayout (walk) failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    VkPushConstantRange pcr_init = {VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(VulkanInitPush)};
    plci.pPushConstantRanges = &pcr_init;
    if (ctx->CreatePipelineLayout(ctx->dev, &plci, NULL, &ctx->pl_init) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkCreatePipelineLayout (init) failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    /* Descriptor pool & single descriptor set bound to all 14 buffers */
    VkDescriptorPoolSize pool_sz = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_NUM_BINDINGS};
    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &pool_sz;
    if (ctx->CreateDescriptorPool(ctx->dev, &dpci, NULL, &ctx->dpool) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkCreateDescriptorPool failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->dpool;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts = &ctx->dsl;
    if (ctx->AllocateDescriptorSets(ctx->dev, &dsai, &ctx->dset) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkAllocateDescriptorSets failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    VkBuffer bound_bufs[VK_NUM_BINDINGS] = {
        ctx->buf_table.buf,
        ctx->buf_x_lo.buf,
        ctx->buf_y_lo.buf,
        ctx->buf_xy4.buf,
        ctx->buf_t.buf,
        ctx->buf_steps.buf,
        ctx->buf_snap.buf,
        ctx->buf_pref_lo.buf,
        ctx->buf_pref_hi.buf,
        ctx->buf_events.buf,
        ctx->buf_cycles.buf,
        ctx->buf_counters.buf,
        ctx->buf_tg_steps.buf,
        ctx->buf_init_reqs.buf,
    };
    VkDescriptorBufferInfo dbis[VK_NUM_BINDINGS];
    VkWriteDescriptorSet writes[VK_NUM_BINDINGS];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0; i < VK_NUM_BINDINGS; i++) {
        dbis[i].buffer = bound_bufs[i];
        dbis[i].offset = 0;
        dbis[i].range  = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ctx->dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    ctx->UpdateDescriptorSets(ctx->dev, VK_NUM_BINDINGS, writes, 0u, NULL);

    /* Command pool, single reusable primary command buffer, and fence */
    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = ctx->qfamily;
    if (ctx->CreateCommandPool(ctx->dev, &cpci, NULL, &ctx->cpool) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkCreateCommandPool failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (ctx->AllocateCommandBuffers(ctx->dev, &cbai, &ctx->cbuf) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkAllocateCommandBuffers failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (ctx->CreateFence(ctx->dev, &fci, NULL, &ctx->fence) != VK_SUCCESS) {
        fprintf(stderr, "[eccp131_vulkan] vkCreateFence failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    /* Compile all 5 specialized SPIR-V 1.3 compute pipelines */
    if (vk_build_pipeline(ctx, eccp131_vk_spv_walk_fast, sizeof(eccp131_vk_spv_walk_fast),
                          ctx->pl_walk, &walk_spec, 0u, &ctx->pso_walk_fast) != 0 ||
        vk_build_pipeline(ctx, eccp131_vk_spv_walk_snap, sizeof(eccp131_vk_spv_walk_snap),
                          ctx->pl_walk, &walk_spec, 0u, &ctx->pso_walk_snap) != 0 ||
        vk_build_pipeline(ctx, eccp131_vk_spv_escape, sizeof(eccp131_vk_spv_escape),
                          ctx->pl_walk, NULL, ctx->helper_wg_size, &ctx->pso_escape) != 0 ||
        vk_build_pipeline(ctx, eccp131_vk_spv_catchup, sizeof(eccp131_vk_spv_catchup),
                          ctx->pl_walk, NULL, ctx->helper_wg_size, &ctx->pso_catchup) != 0 ||
        vk_build_pipeline(ctx, eccp131_vk_spv_init, sizeof(eccp131_vk_spv_init),
                          ctx->pl_init, NULL, ctx->helper_wg_size, &ctx->pso_init) != 0) {
        fprintf(stderr, "[eccp131_vulkan] compute pipeline creation failed on %s\n", ctx->device_name);
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    /* Pre-add +p to rx_m and excess-borrow +2p to ry_m on host, upload table & zero slot buffers */
    DeviceTable131 dev_tbl;
    for (uint32_t i = 0; i < TABLE_LEN; i++) {
        u140m rxp = host_add_p(&table[i].rx_m);
        uvec4_t ryp_ex_lo;
        uint32_t ryp_ex_hi;
        host_prebias_ry_ex(&table[i].ry_m, &ryp_ex_lo, &ryp_ex_hi);
        dev_tbl.rxp_lo[i].x = rxp.v[0]; dev_tbl.rxp_lo[i].y = rxp.v[1];
        dev_tbl.rxp_lo[i].z = rxp.v[2]; dev_tbl.rxp_lo[i].w = rxp.v[3];
        dev_tbl.ryp_lo[i]   = ryp_ex_lo;
        dev_tbl.rxy_hi[i].x = rxp.v[4]; dev_tbl.rxy_hi[i].y = ryp_ex_hi;
    }

    memcpy(ctx->buf_staging.mapped, &dev_tbl, sizeof(dev_tbl));
    if (vk_begin_cb(ctx) != 0) {
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }
    VkBufferCopy tbl_cp = {0, 0, sizeof(dev_tbl)};
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_table.buf, 1u, &tbl_cp);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_x_lo.buf,     0, VK_WHOLE_SIZE, 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_y_lo.buf,     0, VK_WHOLE_SIZE, 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_xy4.buf,      0, VK_WHOLE_SIZE, 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_t.buf,        0, VK_WHOLE_SIZE, 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_steps.buf,    0, VK_WHOLE_SIZE, 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_snap.buf,     0, VK_WHOLE_SIZE, 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_counters.buf, 0, VK_WHOLE_SIZE, 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_tg_steps.buf, 0, VK_WHOLE_SIZE, 0u);
    if (vk_submit_and_wait(ctx) != 0) {
        fprintf(stderr, "[eccp131_vulkan] initial GPU buffer upload/zero failed\n");
        eccp131_vulkan_destroy(ctx);
        return NULL;
    }

    return ctx;
}

ECCP131_API void *eccp131_vulkan_create(const EccP131Params *params, const TableEntry131 *table) {
    return eccp131_vulkan_create_on_device(params, table, -1);
}

ECCP131_API int eccp131_vulkan_context_device_id(void *vctx) {
    if (!vctx) return -1;
    return ((EccP131VulkanContext *)vctx)->device_id;
}

ECCP131_API int eccp131_vulkan_is_phase_aligned(void *vctx) {
    if (!vctx) return 0;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned) return 0;
    return (ctx->slots_aligned && ctx->has_active_slots) ? 1 : 0;
}

ECCP131_API uint64_t eccp131_vulkan_cycle_escapes(void *vctx) {
    if (!vctx) return 0ULL;
    return ((EccP131VulkanContext *)vctx)->total_cycle_escapes;
}

ECCP131_API int eccp131_vulkan_set_cycle_escapes(void *vctx, uint64_t val) {
    if (!vctx) return -1;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned) return -1;
    ctx->total_cycle_escapes = val;
    return 0;
}

ECCP131_API void *eccp131_vulkan_events_ptr(void *vctx) {
    if (!vctx) return NULL;
    return ((EccP131VulkanContext *)vctx)->host_events;
}

ECCP131_API const char *eccp131_vulkan_device_name(void *vctx) {
    if (!vctx) return "";
    return ((EccP131VulkanContext *)vctx)->device_name;
}

ECCP131_API int eccp131_vulkan_set_slot(
    void *vctx,
    uint32_t idx,
    const u140m *x_m,
    const u140m *y_m,
    uint64_t t,
    uint64_t steps,
    uint64_t snap_x,
    uint8_t active,
    uint8_t branch_j
) {
    if (!vctx || !x_m || !y_m) return -1;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned) return -1;
    if ((size_t)idx >= ctx->total_walks) return -1;
    if (active > 1u) return -1;
    if (active != 0u && steps >= ctx->params.max_len) return -1;
    if (!host_u140_lt_p(x_m) || !host_u140_lt_p(y_m)) return -1;
    if (active != 0u && (((y_m->v[0] & 1u) != 0u) || !host_u140_on_curve(x_m, y_m))) return -1;

    uvec4_t xlo = {x_m->v[0], x_m->v[1], x_m->v[2], x_m->v[3]};
    uvec4_t ylo = {y_m->v[0], y_m->v[1], y_m->v[2], y_m->v[3]};
    uvec2_t xy4 = {x_m->v[4] | ((uint32_t)branch_j << 24),
                   y_m->v[4] | ((uint32_t)(active & 1u) << 24)};

    uint8_t *stg = (uint8_t *)ctx->buf_staging.mapped;
    memcpy(stg + 0,  &xlo,    16);
    memcpy(stg + 16, &ylo,    16);
    memcpy(stg + 32, &xy4,    8);
    memcpy(stg + 40, &t,      8);
    memcpy(stg + 48, &steps,  8);
    memcpy(stg + 56, &snap_x, 8);

    if (vk_begin_cb(ctx) != 0) { ctx->poisoned = 1; return -1; }
    VkBufferCopy c0 = {0,  (VkDeviceSize)idx * 16u, 16u};
    VkBufferCopy c1 = {16, (VkDeviceSize)idx * 16u, 16u};
    VkBufferCopy c2 = {32, (VkDeviceSize)idx * 8u,  8u};
    VkBufferCopy c3 = {40, (VkDeviceSize)idx * 8u,  8u};
    VkBufferCopy c4 = {48, (VkDeviceSize)idx * 8u,  8u};
    VkBufferCopy c5 = {56, (VkDeviceSize)idx * 8u,  8u};
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_x_lo.buf,  1u, &c0);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_y_lo.buf,  1u, &c1);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_xy4.buf,   1u, &c2);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_t.buf,     1u, &c3);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_steps.buf, 1u, &c4);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_snap.buf,  1u, &c5);
    if (vk_submit_and_wait(ctx) != 0) { ctx->poisoned = 1; return -1; }

    if (ctx->slot_active_valid) {
        if (ctx->slot_active[idx]) {
            ctx->slot_active[idx] = 0;
            ctx->active_count--;
        }
        if (ctx->active_count == 0) {
            ctx->slots_aligned = 1;
            ctx->has_active_slots = 0;
            ctx->aligned_phase = 0u;
        }
        if (active != 0u) {
            ctx->slot_active[idx] = 1;
            ctx->active_count++;
            if (ctx->slots_aligned) {
                uint32_t ph = (uint32_t)(steps & SNAP_MASK);
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = ph;
                    ctx->has_active_slots = 1;
                } else if (ph != ctx->aligned_phase) {
                    ctx->slots_aligned = 0;
                }
            }
        }
    } else if (ctx->slots_aligned && active != 0u) {
        uint32_t ph = (uint32_t)(steps & SNAP_MASK);
        if (!ctx->has_active_slots) {
            ctx->aligned_phase = ph;
            ctx->has_active_slots = 1;
        } else if (ph != ctx->aligned_phase) {
            ctx->slots_aligned = 0;
        }
    }
    return 0;
}

ECCP131_API int eccp131_vulkan_get_slot(
    void *vctx,
    uint32_t idx,
    u140m *x_m,
    u140m *y_m,
    uint64_t *t,
    uint64_t *steps,
    uint64_t *snap_x,
    uint8_t *active,
    uint8_t *branch_j
) {
    if (!vctx) return -1;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned || (size_t)idx >= ctx->total_walks) return -1;

    if (vk_begin_cb(ctx) != 0) { ctx->poisoned = 1; return -1; }
    VkBufferCopy c0 = {(VkDeviceSize)idx * 16u, 0,  16u};
    VkBufferCopy c1 = {(VkDeviceSize)idx * 16u, 16, 16u};
    VkBufferCopy c2 = {(VkDeviceSize)idx * 8u,  32, 8u};
    VkBufferCopy c3 = {(VkDeviceSize)idx * 8u,  40, 8u};
    VkBufferCopy c4 = {(VkDeviceSize)idx * 8u,  48, 8u};
    VkBufferCopy c5 = {(VkDeviceSize)idx * 8u,  56, 8u};
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_x_lo.buf,  ctx->buf_staging.buf, 1u, &c0);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_y_lo.buf,  ctx->buf_staging.buf, 1u, &c1);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_xy4.buf,   ctx->buf_staging.buf, 1u, &c2);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_t.buf,     ctx->buf_staging.buf, 1u, &c3);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_steps.buf, ctx->buf_staging.buf, 1u, &c4);
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_snap.buf,  ctx->buf_staging.buf, 1u, &c5);
    if (vk_submit_and_wait(ctx) != 0) { ctx->poisoned = 1; return -1; }

    const uint8_t *stg = (const uint8_t *)ctx->buf_staging.mapped;
    uvec4_t xl, yl;
    uvec2_t x4;
    uint64_t tv, sv, snv;
    memcpy(&xl,  stg + 0,  16);
    memcpy(&yl,  stg + 16, 16);
    memcpy(&x4,  stg + 32, 8);
    memcpy(&tv,  stg + 40, 8);
    memcpy(&sv,  stg + 48, 8);
    memcpy(&snv, stg + 56, 8);

    if (x_m) {
        x_m->v[0] = xl.x; x_m->v[1] = xl.y; x_m->v[2] = xl.z; x_m->v[3] = xl.w;
        x_m->v[4] = x4.x & 0x00ffffffu;
    }
    if (y_m) {
        y_m->v[0] = yl.x; y_m->v[1] = yl.y; y_m->v[2] = yl.z; y_m->v[3] = yl.w;
        y_m->v[4] = x4.y & 0x00ffffffu;
    }
    if (t) *t = tv;
    if (steps) *steps = sv;
    if (snap_x) *snap_x = snv;
    if (active) *active = (uint8_t)((x4.y >> 24) & 1u);
    if (branch_j) *branch_j = (uint8_t)(x4.x >> 24);
    return 0;
}

ECCP131_API int eccp131_vulkan_export_slots(
    void *vctx,
    void *out_x_lo,
    void *out_y_lo,
    void *out_xy4,
    void *out_t,
    void *out_steps,
    void *out_snap
) {
    if (!vctx || !out_x_lo || !out_y_lo || !out_xy4 || !out_t || !out_steps || !out_snap) return -1;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned) return -1;

    size_t n = ctx->total_walks;
    if (vk_download_chunked(ctx, out_x_lo,  ctx->buf_x_lo.buf,  0, n * sizeof(uvec4_t)) != 0 ||
        vk_download_chunked(ctx, out_y_lo,  ctx->buf_y_lo.buf,  0, n * sizeof(uvec4_t)) != 0 ||
        vk_download_chunked(ctx, out_xy4,   ctx->buf_xy4.buf,   0, n * sizeof(uvec2_t)) != 0 ||
        vk_download_chunked(ctx, out_t,     ctx->buf_t.buf,     0, n * sizeof(uint64_t)) != 0 ||
        vk_download_chunked(ctx, out_steps, ctx->buf_steps.buf, 0, n * sizeof(uint64_t)) != 0 ||
        vk_download_chunked(ctx, out_snap,  ctx->buf_snap.buf,  0, n * sizeof(uint64_t)) != 0) {
        ctx->poisoned = 1;
        return -1;
    }
    return 0;
}

ECCP131_API int eccp131_vulkan_import_slots(
    void *vctx,
    const void *in_x_lo,
    const void *in_y_lo,
    const void *in_xy4,
    const void *in_t,
    const void *in_steps,
    const void *in_snap
) {
    if (!vctx || !in_x_lo || !in_y_lo || !in_xy4 || !in_t || !in_steps || !in_snap) return -1;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned) return -1;

    size_t n = ctx->total_walks;
    uint64_t max_len = ctx->params.max_len;
    const uint8_t *p_x_lo  = (const uint8_t *)in_x_lo;
    const uint8_t *p_y_lo  = (const uint8_t *)in_y_lo;
    const uint8_t *p_xy4   = (const uint8_t *)in_xy4;
    const uint8_t *p_steps = (const uint8_t *)in_steps;

    int imp_aligned = 1;
    int imp_has_active = 0;
    uint32_t imp_phase = 0u;

    for (size_t i = 0; i < n; i++) {
        uvec4_t xlo, ylo;
        uvec2_t xy4;
        uint64_t steps_i;
        memcpy(&xlo, p_x_lo + i * sizeof(uvec4_t), sizeof(uvec4_t));
        memcpy(&ylo, p_y_lo + i * sizeof(uvec4_t), sizeof(uvec4_t));
        memcpy(&xy4, p_xy4 + i * sizeof(uvec2_t), sizeof(uvec2_t));
        memcpy(&steps_i, p_steps + i * sizeof(uint64_t), sizeof(uint64_t));
        if ((xy4.y & 0xfe000000u) != 0u) return -2;
        u140m xm = {{xlo.x, xlo.y, xlo.z, xlo.w, xy4.x & 0x00ffffffu}};
        u140m ym = {{ylo.x, ylo.y, ylo.z, ylo.w, xy4.y & 0x00ffffffu}};
        if (!host_u140_lt_p(&xm) || !host_u140_lt_p(&ym)) return -2;
        uint32_t active = (xy4.y >> 24) & 1u;
        if (active != 0u) {
            if (steps_i >= max_len) return -2;
            if ((ym.v[0] & 1u) != 0u) return -2;
            if (!host_u140_on_curve(&xm, &ym)) return -2;
            uint32_t ph = (uint32_t)(steps_i & SNAP_MASK);
            if (!imp_has_active) {
                imp_phase = ph;
                imp_has_active = 1;
            } else if (ph != imp_phase) {
                imp_aligned = 0;
            }
        }
    }

    if (vk_upload_chunked(ctx, ctx->buf_x_lo.buf,  0, in_x_lo,  n * sizeof(uvec4_t)) != 0 ||
        vk_upload_chunked(ctx, ctx->buf_y_lo.buf,  0, in_y_lo,  n * sizeof(uvec4_t)) != 0 ||
        vk_upload_chunked(ctx, ctx->buf_xy4.buf,   0, in_xy4,   n * sizeof(uvec2_t)) != 0 ||
        vk_upload_chunked(ctx, ctx->buf_t.buf,     0, in_t,     n * sizeof(uint64_t)) != 0 ||
        vk_upload_chunked(ctx, ctx->buf_steps.buf, 0, in_steps, n * sizeof(uint64_t)) != 0 ||
        vk_upload_chunked(ctx, ctx->buf_snap.buf,  0, in_snap,  n * sizeof(uint64_t)) != 0) {
        ctx->poisoned = 1;
        return -1;
    }

    size_t imp_active_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        uvec2_t xy4;
        memcpy(&xy4, p_xy4 + i * sizeof(uvec2_t), sizeof(uvec2_t));
        uint8_t act = (uint8_t)((xy4.y >> 24) & 1u);
        ctx->slot_active[i] = act;
        imp_active_cnt += act;
    }
    ctx->active_count = imp_active_cnt;
    ctx->slot_active_valid = 1;
    ctx->slots_aligned = imp_aligned;
    ctx->has_active_slots = imp_has_active;
    ctx->aligned_phase = imp_phase;
    return 0;
}

ECCP131_API int eccp131_vulkan_init_slots_batch(
    void *vctx,
    const SlotInitReq131 *reqs,
    uint32_t count,
    const u140m *px_m, const u140m *py_m,
    const u140m *qx_m, const u140m *qy_m,
    const u140m *pqx_m, const u140m *pqy_m,
    uint32_t *out_inf_count
) {
    if (out_inf_count) *out_inf_count = 0u;
    if (!vctx || !px_m || !py_m || !qx_m || !qy_m || !pqx_m || !pqy_m) return -1;
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned) return -1;
    if (count == 0u) return 0;
    if (!reqs || (size_t)count > ctx->total_walks) return -1;
    if (!host_u140_lt_p(px_m) || !host_u140_lt_p(py_m) ||
        !host_u140_lt_p(qx_m) || !host_u140_lt_p(qy_m) ||
        !host_u140_lt_p(pqx_m) || !host_u140_lt_p(pqy_m)) {
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) {
        if ((size_t)reqs[i].idx >= ctx->total_walks) return -1;
    }

    int has_dup = 0;
    uint32_t marked = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t sidx = reqs[i].idx;
        if (ctx->dup_scratch[sidx] != 0u) {
            has_dup = 1;
            break;
        }
        ctx->dup_scratch[sidx] = 1u;
        marked = i + 1u;
    }
    for (uint32_t i = 0; i < marked; i++) {
        ctx->dup_scratch[reqs[i].idx] = 0u;
    }
    if (has_dup) return -1;

    /* Reset counters.overflow (reused as inf_count for init kernel) */
    if (vk_begin_cb(ctx) != 0) { ctx->poisoned = 1; return -1; }
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_counters.buf, 0, sizeof(VulkanRunCounters), 0u);
    if (vk_submit_and_wait(ctx) != 0) { ctx->poisoned = 1; return -1; }

    size_t max_reqs_per_chunk = ctx->init_chunk_cap;
    size_t stg_reqs_cap = (size_t)ctx->buf_staging.size / sizeof(SlotInitReq131);
    if (stg_reqs_cap < max_reqs_per_chunk) max_reqs_per_chunk = stg_reqs_cap;
    if (max_reqs_per_chunk == 0) max_reqs_per_chunk = 1;

    size_t offset = 0;
    while (offset < (size_t)count) {
        size_t chunk = (size_t)count - offset;
        if (chunk > max_reqs_per_chunk) chunk = max_reqs_per_chunk;
        size_t chunk_bytes = chunk * sizeof(SlotInitReq131);
        memcpy(ctx->buf_staging.mapped, reqs + offset, chunk_bytes);

        VulkanInitPush ip;
        ip.count = (uint32_t)chunk;
        ip.w = ctx->params.w;
        ip.px_m = *px_m;   ip.py_m = *py_m;
        ip.qx_m = *qx_m;   ip.qy_m = *qy_m;
        ip.pqx_m = *pqx_m; ip.pqy_m = *pqy_m;

        uint32_t n_wgs = ((uint32_t)chunk + ctx->helper_wg_size - 1u) / ctx->helper_wg_size;

        if (vk_begin_cb(ctx) != 0) { ctx->poisoned = 1; return -1; }
        VkBufferCopy cp = {0, 0, (VkDeviceSize)chunk_bytes};
        ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_staging.buf, ctx->buf_init_reqs.buf, 1u, &cp);
        vk_mem_barrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        ctx->CmdBindPipeline(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pso_init);
        ctx->CmdBindDescriptorSets(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pl_init, 0u, 1u, &ctx->dset, 0u, NULL);
        ctx->CmdPushConstants(ctx->cbuf, ctx->pl_init, VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(ip), &ip);
        ctx->CmdDispatch(ctx->cbuf, n_wgs, 1u, 1u);
        vk_mem_barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy cnt_cp = {0, 0, sizeof(VulkanRunCounters)};
        ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_counters.buf, ctx->buf_cnt_read.buf, 1u, &cnt_cp);
        if (vk_submit_and_wait(ctx) != 0) {
            fprintf(stderr, "[eccp131_vulkan] init_slots command buffer failed\n");
            ctx->poisoned = 1;
            return -1;
        }
        offset += chunk;
    }

    VulkanRunCounters cnts;
    memcpy(&cnts, ctx->buf_cnt_read.mapped, sizeof(cnts));
    uint32_t inf_cnt = cnts.overflow;
    if (out_inf_count) *out_inf_count = inf_cnt;

    if (inf_cnt == 0u) {
        if ((size_t)count == ctx->total_walks) {
            memset(ctx->slot_active, 1, ctx->total_walks);
            ctx->active_count = ctx->total_walks;
            ctx->slot_active_valid = 1;
            ctx->slots_aligned = 1;
            ctx->aligned_phase = 0u;
            ctx->has_active_slots = 1;
        } else if (ctx->slot_active_valid) {
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sidx = reqs[i].idx;
                if (ctx->slot_active[sidx]) {
                    ctx->slot_active[sidx] = 0;
                    ctx->active_count--;
                }
            }
            if (ctx->active_count == 0) {
                ctx->slots_aligned = 1;
                ctx->has_active_slots = 0;
                ctx->aligned_phase = 0u;
            }
            for (uint32_t i = 0; i < count; i++) {
                ctx->slot_active[reqs[i].idx] = 1;
            }
            ctx->active_count += (size_t)count;
            if (ctx->slots_aligned) {
                if (!ctx->has_active_slots) {
                    ctx->aligned_phase = 0u;
                    ctx->has_active_slots = 1;
                } else if (ctx->aligned_phase != 0u) {
                    ctx->slots_aligned = 0;
                }
            }
        } else if (ctx->slots_aligned) {
            if (!ctx->has_active_slots) {
                ctx->aligned_phase = 0u;
                ctx->has_active_slots = 1;
            } else if (ctx->aligned_phase != 0u) {
                ctx->slots_aligned = 0;
            }
        }
    } else if (inf_cnt == count) {
        if ((size_t)count == ctx->total_walks) {
            memset(ctx->slot_active, 0, ctx->total_walks);
            ctx->active_count = 0;
            ctx->slot_active_valid = 1;
            ctx->slots_aligned = 1;
            ctx->aligned_phase = 0u;
            ctx->has_active_slots = 0;
        } else if (ctx->slot_active_valid) {
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sidx = reqs[i].idx;
                if (ctx->slot_active[sidx]) {
                    ctx->slot_active[sidx] = 0;
                    ctx->active_count--;
                }
            }
            if (ctx->active_count == 0) {
                ctx->slots_aligned = 1;
                ctx->has_active_slots = 0;
                ctx->aligned_phase = 0u;
            }
        }
    } else {
        ctx->slot_active_valid = 0;
        if ((size_t)count == ctx->total_walks) {
            ctx->slots_aligned = 1;
            ctx->aligned_phase = 0u;
            ctx->has_active_slots = 1;
        } else if (ctx->slots_aligned) {
            if (!ctx->has_active_slots) {
                ctx->aligned_phase = 0u;
                ctx->has_active_slots = 1;
            } else if (ctx->aligned_phase != 0u) {
                ctx->slots_aligned = 0;
            }
        }
    }
    return 0;
}

static VulkanWalkPush make_walk_push(const EccP131Params *p, uint32_t save_snap, uint32_t target_ph, uint32_t cyc_cnt) {
    VulkanWalkPush pc;
    pc.w = p->w;
    pc._pad0 = 0u;
    pc.dp_mask = p->dp_mask;
    pc.max_len = p->max_len;
    pc.num_threads = p->num_threads;
    pc.batch_per_thread = p->batch_per_thread;
    pc.num_steps = p->num_steps;
    pc.max_events = p->max_events;
    pc.save_snap_on_exit = save_snap;
    pc.target_phase = target_ph;
    pc.cycle_count = cyc_cnt;
    pc._pad1 = 0u;
    return pc;
}

static int run_walk_fast_cb(
    EccP131VulkanContext *ctx,
    const EccP131Params *p,
    uint32_t save_snap_on_exit,
    VulkanRunCounters *out_cnts
) {
    VulkanWalkPush pc = make_walk_push(p, save_snap_on_exit, 0u, 0u);
    if (vk_begin_cb(ctx) != 0) return -1;
    ctx->CmdBindPipeline(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pso_walk_fast);
    ctx->CmdBindDescriptorSets(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pl_walk, 0u, 1u, &ctx->dset, 0u, NULL);
    ctx->CmdPushConstants(ctx->cbuf, ctx->pl_walk, VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(pc), &pc);
    ctx->CmdDispatch(ctx->cbuf, ctx->walk_grid_wgs, 1u, 1u);
    vk_mem_barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp = {0, 0, sizeof(VulkanRunCounters)};
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_counters.buf, ctx->buf_cnt_read.buf, 1u, &cp);
    if (vk_submit_and_wait(ctx) != 0) {
        fprintf(stderr, "[eccp131_vulkan] walk_fast command buffer failed\n");
        return -1;
    }
    memcpy(out_cnts, ctx->buf_cnt_read.mapped, sizeof(VulkanRunCounters));
    return 0;
}

static int run_walk_snap_and_opt_catchup_cb(
    EccP131VulkanContext *ctx,
    const EccP131Params *p,
    int do_catchup,
    uint32_t target_phase,
    VulkanRunCounters *out_cnts
) {
    VulkanWalkPush pc = make_walk_push(p, 0u, target_phase, 0u);
    if (vk_begin_cb(ctx) != 0) return -1;

    /* Reset cycle_count and escaped_count (bytes 4..11 of buf_counters) before pass */
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_counters.buf, offsetof(VulkanRunCounters, cycle_count), 8u, 0u);
    vk_mem_barrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    /* Pass 1: full snap / cycle-detect walk kernel */
    ctx->CmdBindPipeline(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pso_walk_snap);
    ctx->CmdBindDescriptorSets(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pl_walk, 0u, 1u, &ctx->dset, 0u, NULL);
    ctx->CmdPushConstants(ctx->cbuf, ctx->pl_walk, VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(pc), &pc);
    ctx->CmdDispatch(ctx->cbuf, ctx->walk_grid_wgs, 1u, 1u);

    /* Pass 2 (phase-locked mode): escape detected cycles and catch up to target_phase */
    if (do_catchup) {
        vk_mem_barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        ctx->CmdBindPipeline(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pso_catchup);
        ctx->CmdBindDescriptorSets(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pl_walk, 0u, 1u, &ctx->dset, 0u, NULL);
        ctx->CmdPushConstants(ctx->cbuf, ctx->pl_walk, VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(pc), &pc);
        ctx->CmdDispatch(ctx->cbuf, CATCHUP_WGS, 1u, 1u);
    }

    vk_mem_barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp = {0, 0, sizeof(VulkanRunCounters)};
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_counters.buf, ctx->buf_cnt_read.buf, 1u, &cp);
    if (vk_submit_and_wait(ctx) != 0) {
        fprintf(stderr, "[eccp131_vulkan] walk_snap command buffer failed\n");
        return -1;
    }
    memcpy(out_cnts, ctx->buf_cnt_read.mapped, sizeof(VulkanRunCounters));
    return 0;
}

static int run_escape_cycles_cb(
    EccP131VulkanContext *ctx,
    const EccP131Params *p,
    uint32_t cycle_count,
    VulkanRunCounters *out_cnts
) {
    VulkanWalkPush pc = make_walk_push(p, 0u, 0u, cycle_count);
    uint32_t c_grid = (cycle_count + ctx->helper_wg_size - 1u) / ctx->helper_wg_size;
    if (c_grid == 0u) c_grid = 1u;
    if (c_grid > ctx->max_wg_count_x) c_grid = ctx->max_wg_count_x;
    if (vk_begin_cb(ctx) != 0) return -1;
    ctx->CmdBindPipeline(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pso_escape);
    ctx->CmdBindDescriptorSets(ctx->cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pl_walk, 0u, 1u, &ctx->dset, 0u, NULL);
    ctx->CmdPushConstants(ctx->cbuf, ctx->pl_walk, VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(pc), &pc);
    ctx->CmdDispatch(ctx->cbuf, c_grid, 1u, 1u);
    vk_mem_barrier(ctx, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy cp = {0, 0, sizeof(VulkanRunCounters)};
    ctx->CmdCopyBuffer(ctx->cbuf, ctx->buf_counters.buf, ctx->buf_cnt_read.buf, 1u, &cp);
    if (vk_submit_and_wait(ctx) != 0) {
        fprintf(stderr, "[eccp131_vulkan] escape_cycles command buffer failed\n");
        return -1;
    }
    memcpy(out_cnts, ctx->buf_cnt_read.mapped, sizeof(VulkanRunCounters));
    return 0;
}

ECCP131_API uint64_t eccp131_vulkan_run(void *vctx, uint32_t num_steps, uint32_t *out_events, int *out_err) {
    if (out_events) *out_events = 0;
    if (out_err) *out_err = 0;
    if (!vctx) {
        if (out_err) *out_err = -1;
        return 0ULL;
    }
    EccP131VulkanContext *ctx = (EccP131VulkanContext *)vctx;
    if (ctx->poisoned) {
        if (out_err) *out_err = -1;
        return 0ULL;
    }
    if (num_steps == 0u) return 0ULL;

    /* Reset counters & tg_steps before run */
    if (vk_begin_cb(ctx) != 0) {
        ctx->poisoned = 1;
        if (out_err) *out_err = -1;
        return 0ULL;
    }
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_counters.buf, 0, sizeof(VulkanRunCounters), 0u);
    ctx->CmdFillBuffer(ctx->cbuf, ctx->buf_tg_steps.buf, 0, (VkDeviceSize)ctx->tg_steps_len * sizeof(uint64_t), 0u);
    if (vk_submit_and_wait(ctx) != 0) {
        ctx->poisoned = 1;
        if (out_err) *out_err = -1;
        return 0ULL;
    }

    EccP131Params p = ctx->params;
    const int use_split_fast = ctx->slots_aligned &&
                               ctx->has_active_slots &&
                               ((p.max_len & SNAP_MASK) == 0ULL);

    VulkanRunCounters cnts;
    memset(&cnts, 0, sizeof(cnts));
    uint64_t escaped_accum = 0ULL;

    if (use_split_fast) {
        uint32_t ph = ctx->aligned_phase;
        uint32_t rem = num_steps;
        while (rem > 0u) {
            if (ph < SNAP_WINDOW) {
                uint32_t snap_n = SNAP_WINDOW - ph;
                if (snap_n > rem) snap_n = rem;
                uint32_t target_ph = ph + snap_n;
                p.num_steps = snap_n;
                if (run_walk_snap_and_opt_catchup_cb(ctx, &p, 1, target_ph, &cnts) != 0) {
                    ctx->poisoned = 1;
                    if (out_err) *out_err = -1;
                    return 0ULL;
                }
                escaped_accum += (uint64_t)cnts.escaped_count;
                ph = target_ph;
                rem -= snap_n;
            } else {
                uint32_t fast_max = (uint32_t)(SNAP_MASK + 1ULL) - ph;
                uint32_t fast_n = rem < fast_max ? rem : fast_max;
                if (fast_n > ctx->max_steps_per_cb) fast_n = ctx->max_steps_per_cb;
                uint32_t save_snap = (ph + fast_n == (uint32_t)(SNAP_MASK + 1ULL)) ? 1u : 0u;
                p.num_steps = fast_n;
                if (run_walk_fast_cb(ctx, &p, save_snap, &cnts) != 0) {
                    ctx->poisoned = 1;
                    if (out_err) *out_err = -1;
                    return 0ULL;
                }
                ph = (ph + fast_n) & (uint32_t)SNAP_MASK;
                rem -= fast_n;
            }
            if (cnts.overflow != 0u || cnts.ev_count > ctx->params.max_events) {
                break;
            }
        }
        ctx->aligned_phase = ph;
    } else {
        uint32_t rem = num_steps;
        uint32_t executed_slices = 0u;
        int any_cycle = 0;
        while (rem > 0u) {
            uint32_t slice = rem < ctx->max_steps_per_cb ? rem : ctx->max_steps_per_cb;
            p.num_steps = slice;
            if (run_walk_snap_and_opt_catchup_cb(ctx, &p, 0, 0u, &cnts) != 0) {
                ctx->poisoned = 1;
                if (out_err) *out_err = -1;
                return 0ULL;
            }
            executed_slices += slice;
            if (cnts.cycle_count > 0u) {
                any_cycle = 1;
                if (run_escape_cycles_cb(ctx, &p, cnts.cycle_count, &cnts) != 0) {
                    ctx->poisoned = 1;
                    if (out_err) *out_err = -1;
                    return 0ULL;
                }
                escaped_accum += (uint64_t)cnts.escaped_count;
            }
            rem -= slice;
            if (cnts.overflow != 0u || cnts.ev_count > ctx->params.max_events) {
                break;
            }
        }
        if (any_cycle) {
            ctx->slots_aligned = 0;
        } else if (ctx->slots_aligned && ctx->has_active_slots) {
            ctx->aligned_phase = (uint32_t)(((uint64_t)ctx->aligned_phase + (uint64_t)executed_slices) & SNAP_MASK);
        }
    }

    ctx->total_cycle_escapes += escaped_accum;

    if (vk_download_chunked(ctx, ctx->host_tg_steps, ctx->buf_tg_steps.buf,
                            0, (size_t)ctx->tg_steps_len * sizeof(uint64_t)) != 0) {
        ctx->poisoned = 1;
        if (out_err) *out_err = -1;
        return 0ULL;
    }
    uint64_t total_steps = 0ULL;
    for (uint32_t g = 0; g < ctx->tg_steps_len; g++) {
        total_steps += ctx->host_tg_steps[g];
    }

    uint32_t ev = cnts.ev_count;
    uint32_t overflow = cnts.overflow;
    if (overflow != 0u || ev > ctx->params.max_events) {
        ctx->poisoned = 1;
        fprintf(stderr, "[eccp131_vulkan] event buffer overflow: count=%u max=%u sticky=%u\n",
                ev, ctx->params.max_events, overflow);
        if (out_events) *out_events = 0;
        if (out_err) *out_err = -2;
        return total_steps;
    }

    if (ev > 0u) {
        if (vk_download_chunked(ctx, ctx->host_events, ctx->buf_events.buf,
                                0, (size_t)ev * sizeof(EccP131Event)) != 0) {
            ctx->poisoned = 1;
            if (out_err) *out_err = -1;
            return total_steps;
        }
        if (ctx->slot_active_valid) {
            for (uint32_t i = 0; i < ev; i++) {
                uint32_t widx = ctx->host_events[i].walk_idx;
                if ((size_t)widx < ctx->total_walks && ctx->slot_active[widx]) {
                    ctx->slot_active[widx] = 0;
                    ctx->active_count--;
                }
            }
            if (ctx->active_count == 0) {
                ctx->has_active_slots = 0;
                ctx->slots_aligned = 1;
                ctx->aligned_phase = 0u;
            }
        }
    }

    if (out_events) *out_events = ev;
    return total_steps;
}
