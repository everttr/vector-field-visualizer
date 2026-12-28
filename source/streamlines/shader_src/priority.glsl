// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
void main()
{
    uint global_id = gl_GlobalInvocationID.x;
    // Don't compute outside of bounds (it's linear here!)
    if (global_id >= num_streamlines * max_points)
        return;

    // Loop through all points
    uint streamline_start = global_id * max_points;
    float omega_s = 0.0;
    float omega_f;
    vec3 p;
    vec3 p1 = sl_points[streamline_start];
    vec3 p2;
    vec4 c;
    vec2 im;
    vec2 im2;
    float local_ent;
    float max_ent;
    float max_depth;
    float visual_length;
    uint len = sl_ends[global_id];
    for (uint i = 1; i < len; ++i)
    {
        p2 = sl_points[streamline_start + i];

        // Grab point in local coords
        p = (p1 + p2) * 0.5;
        // Convert to normalized screen coords (depth still stored in pre-homogenized c)
        c = local_to_camera_mat * vec4(p, 1.0);
        im = c.xy / c.w;
        im = (im - image_offset) / image_range;

        // Sample entropy, MEP framebuffer
        local_ent = texture(entropy, p / world_dims).x;
        max_ent = texture(MEP_val, im2).x;
        max_depth = texture(MEP_depth, im2).x;

        // Calculate factor to disincentivize features which are smaller on screen
        // (either parallel to camera rays or just far away)
        c = local_to_camera_mat * vec4(p1, 1.0);
        im2 = c.xy / c.w;
        im2 = (im2 - image_offset) / image_range;
        // Technically this is only to the midpoint. Double it for the moral victory.
        visual_length = 2 * length(im - im2);

        // Front priority
        if (c.z < max_depth)
        {
            omega_f = max_ent * (1 - exp(-abs(max_ent - local_ent) * abs(max_depth - c.z)));
            omega_s -= (visual_factor * visual_length + (1 - visual_factor)) * omega_f;
        }
        // Back priority
        else
        {
            omega_f = local_ent * exp(-abs(max_ent - local_ent) * abs(max_depth - c.z));
            omega_s += (visual_factor * visual_length + (1 - visual_factor)) * omega_f;
        }

        p1 = p2;
    }
    priority[global_id] = omega_s;
}