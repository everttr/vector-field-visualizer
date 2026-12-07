// Blender takes care of the uniform, layout, etc. defs for us. Thanks!
void main()
{
    uint global_id = gl_GlobalInvocationID.x;
    // Don't compute outside of bounds (it's linear here!)
    if (global_id >= num_streamlines * max_points)
        return;

    // Loop through all points
    uint streamline_start = global_id * max_points;
    float priority_total = 0.0;
    float priority_frag;
    vec3 p;
    for (uint i = int(sl_ends[global_id])-1; i >= 0; --i)
    {
        // Grab point
        p = sl_points[streamline_start + i]

        // Calculate entropy
        priority_frag = ...
        ////////////////////////////////////////////////
        // todo: implement me
        //
        // input:
        // - vec3 p (streamline point)
        // - vec3 world_dims
        // - sampler3D entropy
        // - sampler2D MEP_val
        // - sampler2D MEP_depth
        // - mat4 proj_mat
        // output:
        // - float[] priority (for this streamline)
        ////////////////////////////////////////////////
        priority_total += priority_frag;
    }
    priority[global_id] = priority_total;
}