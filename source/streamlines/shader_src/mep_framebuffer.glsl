// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
// #define ITERATIONS 100
void main()
{
    uvec2 global_id = gl_GlobalInvocationID.xy;
    uvec2 framebuffer_dims = uvec2(imageSize(MEP_val).xy);
    // Don't compute outside of bounds
    if (global_id.x >= framebuffer_dims.x || global_id.y >= framebuffer_dims.y)
        return;

    // Extract inputs from UBO(s)
    vec3 world_dims = vec3(float_params[0], float_params[1], float_params[2]);
    vec2 image_offset = vec2(float_params[3], float_params[4]);
    vec2 image_range = vec2(float_params[5], float_params[6]);
    float depth_offset = float_params[7];
    float depth_range = float_params[8];
    uint sample_count = uint_params[0];

    // Take a bunch of samples along this ray
    ivec2 image_coord = ivec2(global_id);
    vec2 start = (vec2(global_id) / vec2(framebuffer_dims)) * image_range + image_offset;
    float depth;
    float entropy_val;
    float max_entropy = 0.0;
    float max_depth = 0.0;
    vec4 c;
    vec3 p;
    float b = depth_range / sample_count * 0.5;
    vec3 b_min = vec3(-b, -b, -b);
    vec3 b_max = world_dims - b_min;
    for (uint i = sample_count; i > 0; --i)
    {
        // Get world pos at curr ray length
        depth = depth_offset + depth_range * (float(i) / float(sample_count));
        c = inv_proj_mat * vec4(start, 0, 1);
        c.xyz /= c.w; // camera local
        p = c.xyz * -(depth / c.z); // normalize such that depth of projected plane is correct
        p = (cam_to_vf_mat * vec4(p, 1)).xyz;
        // Manual clamping required because texture extend mode 'clamp to border'
        //  with linear interpolation makes borders blend with black
        //  (also allows a dilated edge which helps with discrete sampling)
        if (p.x < b_min.x || p.y < b_min.y || p.z < b_min.z ||
            p.x > b_max.x || p.y > b_max.y || p.z > b_max.z)
            continue;

        // Sample entropy field & write if new max
        entropy_val = texture(entropy, p / world_dims).x;
        if (max_entropy < entropy_val)
        {
            max_entropy = entropy_val;
            max_depth = depth;
        }
    }

    // Write once sure of answer
    imageStore(MEP_val, image_coord, vec4(max_entropy, 0, 0, 0));
    imageStore(MEP_depth, image_coord, vec4(max_depth, 0, 0, 0));
}