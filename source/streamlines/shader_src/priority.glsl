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
    vec3 c;
    float local_ent;
    float max_ent;
    float max_depth;
    for (uint i = int(sl_ends[global_id])-1; i >= 0; --i)
    {
        // Grab point in local & camera coords
        p = sl_points[streamline_start + i];
        c = ((local_to_camera_mat * vec4(p, 1.0)).xyz + norm_offset) * norm_scale;

        // Sample entropy, MEP framebuffer
        local_ent = texture(entropy, p).x;
        max_ent = texture(MEP_val, c.xy).x;
        max_depth = texture(MEP_depth, c.xy).x;

        // Front priority
        if (c.z < max_depth)
            omega -= max_ent * (1 - exp(-abs(max_ent - local_ent) * abs(c.z - max_depth)));
        // Back priority
        else
            omega += local_ent * exp(-abs(max_ent - local_ent) * abs(c.z - max_depth));
    }
    priority[global_id] = omega;
}