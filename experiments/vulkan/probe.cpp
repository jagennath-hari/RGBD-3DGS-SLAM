// A headless Vulkan compute fixture. No window system or external scene needed.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

using Vec = std::array<float, 4>;
struct Splat { Vec center, rgba; };
struct Fixture {
    Splat splats[3];
    Vec target[256], rgbz[256];
    float alpha[256];
    Vec grad_loss, rate_mode;
};
static_assert(sizeof(Fixture) == 3 * 32 + 256 * (2 * 16 + 4) + 32);

static void check(VkResult result) {
    if (result != VK_SUCCESS)
        throw std::runtime_error("Vulkan error " + std::to_string(result));
}

struct Compute {
    VkInstance instance{};
    VkDevice device{};
    VkQueue queue{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDescriptorSetLayout layout{};
    VkDescriptorPool pool{};
    VkShaderModule shader{};
    VkPipelineLayout pipeline_layout{};
    VkPipeline pipeline{};
    VkCommandPool commands{};
    VkCommandBuffer dispatch{};
    Fixture *data{};

    void init(const char *path) {
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        check(vkCreateInstance(&info, nullptr, &instance));
        uint32_t count = 0, family = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        if (!count) throw std::runtime_error("No Vulkan device");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
        VkPhysicalDevice gpu{};
        VkPhysicalDeviceProperties props{};
        for (auto candidate : devices) {
            vkGetPhysicalDeviceProperties(candidate, &props);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
            std::vector<VkQueueFamilyProperties> queues(count);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, queues.data());
            for (family = 0; family < count; ++family)
                if (queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT) break;
            if (family < count) {
                gpu = candidate;
                break;
            }
        }
        if (!gpu) throw std::runtime_error("No Vulkan compute queue");
        std::cout << "Vulkan device: " << props.deviceName << '\n';
        float priority = 1;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        check(vkCreateDevice(gpu, &device_info, nullptr, &device));
        vkGetDeviceQueue(device, family, 0, &queue);

        VkBufferCreateInfo buf{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buf.size = sizeof(Fixture);
        buf.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(device, &buf, nullptr, &buffer));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkPhysicalDeviceMemoryProperties mem;
        vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = req.size;
        constexpr auto flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t i = 0;
        for (; i < mem.memoryTypeCount; ++i)
            if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags)
                break;
        if (i == mem.memoryTypeCount) throw std::runtime_error("No coherent host-visible buffer");
        alloc.memoryTypeIndex = i;
        check(vkAllocateMemory(device, &alloc, nullptr, &memory));
        check(vkBindBufferMemory(device, buffer, memory, 0));
        void *mapped = nullptr;
        check(vkMapMemory(device, memory, 0, sizeof(Fixture), 0, &mapped));
        data = new (mapped) Fixture{};

        constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        VkDescriptorSetLayoutBinding binding{0, storage, 1, VK_SHADER_STAGE_COMPUTE_BIT};
        VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_info.bindingCount = 1;
        set_info.pBindings = &binding;
        check(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &layout));
        VkDescriptorPoolSize size{storage, 1};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.poolSizeCount = pool_info.maxSets = 1;
        pool_info.pPoolSizes = &size;
        check(vkCreateDescriptorPool(device, &pool_info, nullptr, &pool));
        VkDescriptorSetAllocateInfo set_alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_alloc.descriptorPool = pool;
        set_alloc.descriptorSetCount = 1;
        set_alloc.pSetLayouts = &layout;
        VkDescriptorSet set;
        check(vkAllocateDescriptorSets(device, &set_alloc, &set));
        VkDescriptorBufferInfo buffer_info{buffer, 0, sizeof(Fixture)};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = set;
        write.descriptorType = storage;
        write.descriptorCount = 1;
        write.pBufferInfo = &buffer_info;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

        std::ifstream file(path, std::ios::binary | std::ios::ate);
        auto bytes = file.tellg();
        if (bytes <= 0 || bytes % 4) throw std::runtime_error("Invalid shader");
        std::vector<uint32_t> code(bytes / 4);
        if (!file.seekg(0).read(reinterpret_cast<char *>(code.data()), bytes))
            throw std::runtime_error("Cannot read shader");
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = bytes;
        module.pCode = code.data();
        check(vkCreateShaderModule(device, &module, nullptr, &shader));
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &layout;
        check(vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout));
        VkComputePipelineCreateInfo compute{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        compute.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        compute.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        compute.stage.module = shader;
        compute.stage.pName = "main";
        compute.layout = pipeline_layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &compute, nullptr, &pipeline));

        VkCommandPoolCreateInfo cmd_pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cmd_pool.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &cmd_pool, nullptr, &commands));
        VkCommandBufferAllocateInfo cmd{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cmd.commandPool = commands;
        cmd.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &cmd, &dispatch));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(dispatch, &begin));
        vkCmdBindPipeline(dispatch, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(dispatch, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                0, 1, &set, 0, nullptr);
        vkCmdDispatch(dispatch, 1, 1, 1);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(dispatch, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(dispatch));
    }

    void run() {
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &dispatch;
        check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        check(vkQueueWaitIdle(queue));
    }

    ~Compute() {
        if (device) {
            vkDestroyCommandPool(device, commands, nullptr);
            vkDestroyPipeline(device, pipeline, nullptr);
            vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            vkDestroyShaderModule(device, shader, nullptr);
            vkDestroyDescriptorPool(device, pool, nullptr);
            vkDestroyDescriptorSetLayout(device, layout, nullptr);
            if (data) vkUnmapMemory(device, memory);
            vkDestroyBuffer(device, buffer, nullptr);
            vkFreeMemory(device, memory, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }
};

// Independent double-precision forward pass for reference and finite differences.
using Pixel = std::array<double, 5>;
static Pixel render(const Fixture &f, int id, int axis = -1, double shift = 0) {
    if (f.rate_mode[3]) {
        // Independent ray / plane intersection with a normal and tangent basis.
        const Splat &s = f.splats[1];
        const double tx = s.center[0] + (axis == 0 ? shift : 0);
        const double tilt = s.center[1] + (axis == 1 ? shift : 0);
        const double z0 = s.center[2] + (axis == 2 ? shift : 0);
        const double x = (id % 16 - 7.5) / 15, y = (id / 16 - 7.5) / 15;
        const double sn = std::sin(tilt), cs = std::cos(tilt);
        const double z = (z0 * cs - tx * sn) / (sn * x + cs);
        const double u = (x * z + tx) * cs - (z - z0) * sn, v = y * z;
        const double a = s.rgba[3] * std::exp(-0.5 * (u*u + v*v) / (s.center[3]*s.center[3]));
        return {a*s.rgba[0], a*s.rgba[1], a*s.rgba[2], a*z, a};
    }
    Pixel out{};
    for (int i = 0; i < 3; ++i) {
        const Splat &s = f.splats[i];
        auto center = [&](int k) { return s.center[k] + (i == 1 && k == axis ? shift : 0.0); };
        double dx = id % 16 - center(0), dy = id / 16 - center(1);
        double a = s.rgba[3] * std::exp(-0.5 * (dx*dx + dy*dy) / (center(3)*center(3)));
        if (a < 1.0 / 255.0) continue;
        double w = a * (1 - out[4]);
        for (int k = 0; k < 3; ++k) out[k] += w * s.rgba[k];
        out[3] += w * center(2);
        out[4] += w;
    }
    return out;
}

static double loss(const Fixture &f, int axis, double shift) {
    double result = 0;
    for (int p = 0; p < 256; ++p) {
        auto expected = render(f, p, axis, shift);
        for (int c = 0; c < 4; ++c) {
            double r = expected[c] - f.target[p][c];
            result += 0.5 * r * r;
        }
    }
    return result;
}

static void test(Compute &gpu, bool disk) {
    std::cout << (disk ? "H oriented disk" : "G projected splats") << '\n';
    auto &f = *gpu.data;
    f.splats[0] = {{4, 6, 1, 2.2f}, {0.8f, 0.1f, 0.5f, 0.8f}};
    f.splats[1] = {{8, 7, 2, 2.5f}, {0.2f, 0.8f, 0.3f, 0.9f}};
    f.splats[2] = {{11, 10, 3, 3}, {0.1f, 0.3f, 0.9f, 0.7f}};
    Vec &fit = f.splats[1].center;
    f.rate_mode = disk ? Vec{0.003f, 0.02f, 0.025f, 1} : Vec{0.16f, 0.16f, 0.06f, 0};
    if (disk) fit = {0.04f, 0.5f, 2, 0.5f};
    const Vec truth = fit;
    for (int p = 0; p < 256; ++p) std::copy_n(render(f, p).begin(), 4, f.target[p].begin());
    fit = disk ? Vec{-0.07f, 0.29f, 2.2f, 0.5f} : Vec{6.7f, 8.2f, 2.3f, 2.5f};
    double max_error = 0, max_gradient_error = 0, initial = 0, final = 0;
    for (int step = 0; step <= 60; ++step) {
        if (step == 60) f.rate_mode = {0, 0, 0, f.rate_mode[3]};
        const Fixture before = f;
        gpu.run();
        const Vec totals = f.grad_loss;
        for (float value : totals)
            if (!std::isfinite(value)) throw std::runtime_error("Non-finite gradient");
        for (int p = 0; p < 256; ++p) {
            Pixel ref = render(before, p);
            for (int c = 0; c < 5; ++c) {
                double value = c == 4 ? f.alpha[p] : f.rgbz[p][c];
                if (!std::isfinite(value)) throw std::runtime_error("Non-finite render");
                max_error = std::max(max_error, std::abs(value - ref[c]));
            }
        }
        if (!step) initial = totals[3];
        if (!step || disk) {
            for (int c = 0; c < 3; ++c) {
                constexpr double h = 1e-5;
                double fd = (loss(before, c, h) - loss(before, c, -h)) / (2 * h);
                double err = std::abs(totals[c] - fd);
                max_gradient_error = std::max(max_gradient_error, err);
                // The disk residual depends on per-ray division and FP32 trig.
                // Bound the absolute error in its summed gradient to < 4e-7 per pixel on average.
                if (err > (disk ? 1e-4 : 2e-5))
                    throw std::runtime_error("Derivative mismatch on axis " + std::to_string(c)
                        + " Vulkan " + std::to_string(totals[c]) + " CPU " + std::to_string(fd));
            }
        }
        final = totals[3];
    }
    std::cout << "Max RGB/depth/alpha error: " << max_error
              << "\nMax gradient error: " << max_gradient_error
              << "\nLoss: " << initial << " -> " << final
              << "\nRecovered parameters: " << fit[0] << ' ' << fit[1] << ' ' << fit[2] << '\n';
    if (max_error > 2e-6 || !(final < initial * 1e-6)
        || std::abs(fit[0]-truth[0]) > 1e-3 || std::abs(fit[1]-truth[1]) > 1e-3
        || std::abs(fit[2]-truth[2]) > 1e-3)
        throw std::runtime_error("Vulkan numerical check failed");
}

int main(int argc, char **argv) try {
    if (argc != 2) throw std::runtime_error("Expected shader filename");
    Compute gpu;
    gpu.init(argv[1]);
    test(gpu, false);
    test(gpu, true);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
