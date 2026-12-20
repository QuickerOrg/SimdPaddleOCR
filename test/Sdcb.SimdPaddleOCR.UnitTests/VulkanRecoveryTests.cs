#if !USE_NS20_LIBRARY
using Sdcb.SimdOnnx.Backends.Vulkan;
using Sdcb.SimdOnnx.Engine;
using Sdcb.SimdPaddleOCR.Models.ChineseV6Tiny;
using Sdcb.SimdPaddleOCR.OnnxSharp;

namespace Sdcb.SimdPaddleOCR.UnitTests;

public class VulkanRecoveryTests
{
    [Fact]
    public unsafe void FreeReleasesBothHandlesAndCanBeRepeated()
    {
        VkBackend backend;
        try { backend = VkBackend.Default; }
        catch (Exception e) { Assert.Skip($"No Vulkan device: {e.Message}"); return; }
        var b = backend.Dev.NewStorageBuffer(4096, hostVisible: true);
        try
        {
            Assert.NotEqual(IntPtr.Zero, b.Buffer);
            Assert.NotEqual(IntPtr.Zero, b.Memory);
            b.Map();
        }
        finally { b.Free(); }
        Assert.Equal(IntPtr.Zero, b.Buffer);
        Assert.Equal(IntPtr.Zero, b.Memory);
        Assert.Equal(0UL, b.AllocSize);
        b.Free();
    }

    [Fact]
    public unsafe void FailedStagingGrowthClearsOwnershipBeforeAllocation()
    {
        // This test owns no native Vulkan objects.
        VkBuffer? buffer = new();
        ulong capacity = 64;
        float* mapping = (float*)1;
        bool sawClearedState = false;
        try
        {
            VkBuffer.ReplaceMapped(ref buffer, ref capacity, ref mapping, 80, size =>
            {
                Assert.Equal(96UL, size);
                sawClearedState = buffer is null && capacity == 0 && mapping == null;
                throw new InvalidOperationException("Test allocator unavailable");
            });
            Assert.Fail("The allocator failure must reach the caller");
        }
        catch (InvalidOperationException)
        {
            Assert.True(sawClearedState);
            Assert.Null(buffer);
            Assert.Equal(0UL, capacity);
            Assert.True(mapping == null);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void UnavailableVulkanDuringWarmupKeepsRecognizingOnCpu(bool batch)
    {
        using var stream = ChineseV6TinyModel.Recognition.OpenRead();
        using var model = Model.Load(stream);
        int[] shape = [1, 3, 48, 128];
        using var compiled = batch
            ? new OnnxSharp.CompiledModel(model, 2)
            : new OnnxSharp.CompiledModel(model, shape, 2);
        if (batch) Assert.NotNull(compiled.ResolveHead(shape));
        using var expected = new CpuOcrSession(compiled);
        int attempts = 0;
        using var actual = new GpuOcrSession(compiled, metal: false, getVulkan: () =>
        {
            attempts++;
            throw new InvalidOperationException("Test device provider unavailable");
        });
        if (batch)
        {
            Assert.True(actual.CanRunMany);
            actual.ReshapeMany([shape]);
            Assert.False(actual.TryResolveManyHead(out _, out _));
        }

        Assert.False(actual.GpuAlive);
        Assert.False(actual.CanRunMany);
        foreach (int width in new[] { 128, 160, 128 })
        {
            int[] next = [1, 3, 48, width];
            expected.Reshape(next);
            actual.Reshape(next);
            Span<float> input = actual.InputData;
            for (int i = 0; i < input.Length; i++) input[i] = MathF.Sin(i * 0.037f);
            Assert.Equal(expected.RunInternal(input).ToArray(), actual.RunInternal(input).ToArray());
        }
        Assert.Equal(1, attempts);
    }
}
#endif
