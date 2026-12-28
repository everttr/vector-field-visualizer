// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
#define EPSILON 0.00000001

vec3 rand_pos(float p)
{
    // let's hope this is good enough!
    // (it's unstable at high values so the seed should be small... not preferred)
    return vec3(
        fract(sin(p * 16.43728) * 57481.12347),
        fract(sin(p * 83.84763) * 43758.73547),
        fract(sin(p * 52.16587) * 46831.46345)
    );
    // (I thought some bitwise shenanigans would be better, but I don't have the time to test it any further)
    // return vec3(
    //     fract(intBitsToFloat(floatBitsToInt(p * 1624.43728) ^ 0x138C)),
    //     fract(intBitsToFloat(floatBitsToInt(p * 8368.84763) ^ 0x7588)),
    //     fract(intBitsToFloat(floatBitsToInt(p * 5217.16587) ^ 0xDE71))
    // );
}

void main()
{
    uint global_id = gl_GlobalInvocationID.x;
    // Don't compute outside of bounds (it's linear here!)
    if (global_id >= seed_count)
        return;

    // Starting position (grid-based), [0, 1]
    vec3 start = rand_pos(int(global_id) + seed);

    // Forward loop!
    vec3 p = start;
    vec3 v;
    uint i;
    uint points_index = (global_id * step_count) << 1;
    vec3 divsafe_world_dims = vec3(
        world_dims.x < EPSILON ? 1 : world_dims.x,
        world_dims.y < EPSILON ? 1 : world_dims.y,
        world_dims.z < EPSILON ? 1 : world_dims.z
    );
    for (i = 0; i < step_count; ++i)
    {
        // Boundary condition
        // (clipping done separately because it's comparatively intensive)
        if (p.x < 0 || p.y < 0 || p.z < 0 ||
            p.x > 1 || p.y > 1 || p.z > 1)
            break;

        // Step vector just a little
        v = normalize(vec3(texture(vf_data, p))) / divsafe_world_dims;
        p += v * step_size;

        // Write streamline point output
        sl_points[points_index + i] = p * world_dims;
    }
    // Record (exclusive) end index
    sl_ends[global_id << 1] = int(i);

    // Backward loop!
    p = start;
    points_index += step_count;
    for (i = 0; i < step_count; ++i)
    {
        // Boundary condition
        // (clipping done separately because it's comparatively intensive)
        if (p.x < 0 || p.y < 0 || p.z < 0 ||
            p.x > 1 || p.y > 1 || p.z > 1)
            break;

        // Step vector just a little
        v = normalize(vec3(texture(vf_data, p))) / divsafe_world_dims;
        p += v * -step_size;

        // Write streamline point output
        sl_points[points_index + i] = p * world_dims;
    }
    // Record (exclusive) end index
    sl_ends[(global_id << 1) + 1] = int(i);
}