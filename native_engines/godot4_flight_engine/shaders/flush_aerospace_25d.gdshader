shader_type spatial;
render_mode blend_mix, depth_draw_opaque, cull_disabled, diffuse_burley, specular_schlick_ggx;

// Teleion Godot 4.8 Forward+ Metal Dual-Ortho 2.5D Flush Aerospace PBR Shader
// Zero protruding button rivets — flush sub-millimeter hairline panel seams +
// real dual-view Top (UV) + Side (UV2) photographic relief + Airy thermal bluing.

uniform sampler2D albedo_atlas : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D normal_atlas : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D orm_atlas : filter_linear_mipmap_anisotropic;

uniform float base_metallic : hint_range(0.0, 1.0) = 0.54;
uniform float base_roughness : hint_range(0.05, 1.0) = 0.42;
uniform float normal_strength : hint_range(0.0, 2.0) = 0.95;
uniform float crevice_strength : hint_range(0.0, 1.5) = 0.85;
uniform float thermal_irid : hint_range(0.0, 1.0) = 0.24;
uniform float wetness : hint_range(0.0, 1.0) = 0.08;

varying vec3 v_obj_normal;
varying vec3 v_obj_pos;

vec3 airy_thin_film(float cos_theta, float thick_nm) {
	float sin2 = max(0.0, 1.0 - cos_theta * cos_theta);
	float opd = 2.0 * 1.92 * thick_nm * sqrt(max(0.05, 1.0 - sin2 / (1.92 * 1.92)));
	return 0.5 + 0.5 * cos(6.2831853 * opd / vec3(630.0, 535.0, 460.0) + vec3(0.0, 0.45, 0.95));
}

void vertex() {
	v_obj_normal = normalize(NORMAL);
	v_obj_pos = VERTEX;
}

void fragment() {
	vec3 an = abs(normalize(v_obj_normal));
	float w_top = pow(max(an.y, 0.001), 1.85);
	float w_side = pow(max(an.x + 0.55 * an.z, 0.001), 1.85);
	float w_sum = max(w_top + w_side, 0.001);
	w_top /= w_sum;
	w_side /= w_sum;

	vec3 alb = texture(albedo_atlas, UV).rgb * w_top + texture(albedo_atlas, UV2).rgb * w_side;
	vec3 orm = texture(orm_atlas, UV).rgb * w_top + texture(orm_atlas, UV2).rgb * w_side;
	vec3 nrm = texture(normal_atlas, UV).rgb * w_top + texture(normal_atlas, UV2).rgb * w_side;

	float crevice_ao = mix(1.0, orm.r, clamp(crevice_strength, 0.0, 1.5));
	float flush_seam = (mod(abs(v_obj_pos.x), 1.32) < 0.008 || mod(abs(v_obj_pos.z), 1.12) < 0.008) ? 0.84 : 1.0;

	float ndotv = clamp(abs(dot(NORMAL, VIEW)), 0.05, 1.0);
	float hot_zone = smoothstep(3.0, 12.0, abs(v_obj_pos.z));
	vec3 irid = airy_thin_film(ndotv, 385.0 + v_obj_pos.z * 4.0);
	vec3 irid_tint = mix(vec3(1.0), irid, thermal_irid * hot_zone);

	float wet_dark = mix(1.0, 0.66, wetness);
	ALBEDO = alb * crevice_ao * flush_seam * irid_tint * wet_dark;
	METALLIC = base_metallic;
	float r_mix = mix(base_roughness, orm.g, 0.58);
	ROUGHNESS = clamp(mix(r_mix, 0.14, wetness * 0.72), 0.12, 0.92);
	AO = crevice_ao;
	NORMAL_MAP = nrm;
	NORMAL_MAP_DEPTH = normal_strength;
	CLEARCOAT = 0.22 + 0.55 * wetness;
	CLEARCOAT_ROUGHNESS = mix(0.26, 0.08, wetness);
}
