// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
void main()
{
    uint global_id = gl_GlobalInvocationID.x;
    // Don't compute outside of bounds (it's linear here!)
    if (global_id >= num_streamlines * max_points)
        return;

    // Loop through all points
    uint streamline_start = global_id * max_points;
    float omega = 0.0;
    vec3 p;
    vec4 c;
    vec2 im;
    float local_ent;
    float max_ent;
    float max_depth;
    uint len = sl_ends[global_id];
    for (uint i = 0; i < len; ++i)
    {
        // Grab point in local coords
        p = sl_points[streamline_start + i];
        // Convert to normalized screen coords (depth still stored in pre-homogenized c)
        c = local_to_camera_mat * vec4(p, 1.0);
        im = c.xy / c.w;
        im = (im - image_offset) / image_range;

        // Sample entropy, MEP framebuffer
        local_ent = texture(entropy, p / world_dims).x;
        max_ent = texture(MEP_val, im).x;
        max_depth = texture(MEP_depth, im).x;

        // Front priority
        if (c.z < max_depth)
            omega -= max_ent * (1 - exp(-abs(max_ent - local_ent) * abs(max_depth - c.z)));
        // Back priority
        else
            omega += local_ent * exp(-abs(max_ent - local_ent) * abs(max_depth - c.z));
    }
    priority[global_id] = omega;
}