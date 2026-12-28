// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
#define EPSILON 0.00000001

void main()
{
    uvec3 global_id = gl_GlobalInvocationID;
    // Don't compute outside of bounds
    if (global_id.x >= seed_dims.x || global_id.y >= seed_dims.y || global_id.z >= seed_dims.z)
        return;

    // Starting position (grid-based), [0, 1]
    vec3 start = vec3(global_id) / vec3(seed_dims - uvec3(1, 1, 1));

    // (this is basically computing "gl_LocalInvocationIndex" -- why isn't this in the spec?)
    uint seed_index =
       ((gl_WorkGroupID.z * gl_NumWorkGroups.x * gl_NumWorkGroups.y +
         gl_WorkGroupID.y * gl_NumWorkGroups.x +
         gl_WorkGroupID.x) * gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z
        + gl_LocalInvocationIndex);

    // Forward loop!
    vec3 p = start;
    vec3 v;
    uint i;
    uint points_index = (seed_index * step_count) << 1;
    vec3 divsafe_world_dims = vec3(
        world_dims.x < EPSILON ? 1 : world_dims.x,
        world_dims.y < EPSILON ? 1 : world_dims.y,
        world_dims.z < EPSILON ? 1 : world_dims.z
    );
    for (i = 0; i < step_count; ++i)
    {
        // Step vector just a little
        v = normalize(vec3(texture(vf_data, p))) / divsafe_world_dims;
        p += v * step_size;

        // Boundary condition
        // (clipping done separately because it's comparatively intensive)
        if (p.x < 0 || p.y < 0 || p.z < 0 ||
            p.x > 1 || p.y > 1 || p.z > 1)
            break;

        // Write streamline point output
        sl_points[points_index + i] = p * world_dims;
    }
    // Record (exclusive) end index
    sl_ends[seed_index << 1] = int(i);

    // Backward loop!
    p = start;
    points_index += step_count;
    for (i = 0; i < step_count; ++i)
    {
        // Step vector just a little
        v = normalize(vec3(texture(vf_data, p))) / divsafe_world_dims;
        p += v * -step_size;

        // Boundary condition
        // (clipping done separately because it's comparatively intensive)
        if (p.x < 0 || p.y < 0 || p.z < 0 ||
            p.x > 1 || p.y > 1 || p.z > 1)
            break;

        // Write streamline point output
        sl_points[points_index + i] = p * world_dims;
    }
    // Record (exclusive) end index
    sl_ends[(seed_index << 1) + 1] = int(i);
}