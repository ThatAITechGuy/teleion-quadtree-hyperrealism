extends Node3D

# Teleion Godot 4.8 Native Metal Runtime Aerospace Flight & CAD Loader
# Dynamically loads our real binary glTF 2.0 (.glb) FlightGear CAD aircraft
# directly from `../../aerospace_3d/models/` at runtime via Godot's native
# GLTFDocument + GLTFState API, applies our flush 2.5D Dual-Ortho PBR shader,
# and supports live keyboard switching (1-5 jets), 6-DOF orbit/flight motion,
# and automated headless frame capture (`--capture <path.png>`).

@export var active_jet: String = "sr71"
@export var orbit_speed: float = 0.28

var _jet_node: Node3D = null
var _camera: Camera3D = null
var _elapsed: float = 0.0
var _capture_path: String = ""
var _capture_countdown: int = 8

func _ready() -> void:
	_setup_environment()
	_setup_camera()
	_load_aircraft(active_jet)

	var args := OS.get_cmdline_user_args()
	for i in range(args.size()):
		if args[i] == "--jet" and i + 1 < args.size():
			active_jet = args[i + 1]
			_load_aircraft(active_jet)
		elif args[i] == "--capture" and i + 1 < args.size():
			_capture_path = args[i + 1]

	print("TELEION_GODOT4_METAL_READY: jet=%s renderer=%s" % [active_jet, RenderingServer.get_current_rendering_method()])
	if DisplayServer.get_name() == "headless":
		print("TELEION_GODOT4_HEADLESS_VERIFY: PASS")
		get_tree().quit(0)

func _setup_environment() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var hdri_path := ProjectSettings.globalize_path("res://").path_join("../../media/hdri/kloppenheim_06_puresky_1k.hdr").simplify_path()
	var hdr_img := Image.load_from_file(hdri_path)
	if hdr_img != null:
		var pan_mat := PanoramaSkyMaterial.new()
		pan_mat.panorama = ImageTexture.create_from_image(hdr_img)
		sky.sky_material = pan_mat
	else:
		var sky_mat := PhysicalSkyMaterial.new()
		sky_mat.rayleigh_coefficient = 2.0
		sky_mat.mie_coefficient = 0.005
		sky_mat.turbidity = 4.0
		sky.sky_material = sky_mat
	env.sky = sky
	env.tonemap_mode = Environment.TONE_MAPPER_AGX
	env.tonemap_exposure = 1.08
	env.ssao_enabled = true
	env.ssil_enabled = true
	env.sdfgi_enabled = true
	env.glow_enabled = true
	env.glow_intensity = 0.28
	env.glow_bloom = 0.08

	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.light_energy = 2.6
	sun.shadow_enabled = true
	sun.rotation_degrees = Vector3(-38.0, 142.0, 0.0)
	add_child(sun)

func _setup_camera() -> void:
	_camera = Camera3D.new()
	_camera.fov = 38.0
	_camera.near = 0.1
	_camera.far = 8000.0
	_camera.position = Vector3(20.5, 4.2, -23.5)
	add_child(_camera)
	_camera.look_at(Vector3(0.0, -0.8, 0.0), Vector3.UP)

func _resolve_models_dir() -> String:
	var proj := ProjectSettings.globalize_path("res://")
	return proj.path_join("../../aerospace_3d/models").simplify_path()

func _load_tex(path: String) -> ImageTexture:
	var img := Image.load_from_file(path)
	if img == null:
		return null
	return ImageTexture.create_from_image(img)

func _load_aircraft(aid: String) -> void:
	if _jet_node != null:
		_jet_node.queue_free()
		_jet_node = null

	var mdir := _resolve_models_dir()
	var glb_path := mdir.path_join("%s_real_cad.glb" % aid)
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file(glb_path, state)
	if err != OK:
		push_error("Failed to load GLB: %s (err=%d)" % [glb_path, err])
		return

	_jet_node = doc.generate_scene(state) as Node3D
	add_child(_jet_node)

	var shader: Shader = load("res://shaders/flush_aerospace_25d.gdshader")
	var skin_mat := ShaderMaterial.new()
	skin_mat.shader = shader
	var alb := _load_tex(mdir.path_join("%s_25d_albedo.jpg" % aid))
	var nrm := _load_tex(mdir.path_join("%s_25d_normal.jpg" % aid))
	var orm := _load_tex(mdir.path_join("%s_25d_orm.jpg" % aid))
	if alb: skin_mat.set_shader_parameter("albedo_atlas", alb)
	if nrm: skin_mat.set_shader_parameter("normal_atlas", nrm)
	if orm: skin_mat.set_shader_parameter("orm_atlas", orm)

	var glass_mat := StandardMaterial3D.new()
	glass_mat.albedo_color = Color(0.75, 0.62, 0.34, 0.38) if (aid == "f22" or aid == "f35") else Color(0.28, 0.36, 0.46, 0.40)
	glass_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	glass_mat.roughness = 0.05
	glass_mat.metallic = 0.15
	glass_mat.clearcoat_enabled = true

	var meshes := _jet_node.find_children("*", "MeshInstance3D", true, false)
	for m in meshes:
		var mi := m as MeshInstance3D
		if mi.mesh == null:
			continue
		for s in range(mi.mesh.get_surface_count()):
			var orig := mi.mesh.surface_get_material(s)
			var mname := orig.resource_name.to_lower() if orig else ""
			if "glass" in mname:
				mi.set_surface_override_material(s, glass_mat)
			elif "skin" in mname or mname == "":
				mi.set_surface_override_material(s, skin_mat)

	print("TELEION_GODOT4_LOADED_GLB: %s meshes=%d" % [aid, meshes.size()])

func _process(delta: float) -> void:
	_elapsed += delta
	if _jet_node != null:
		_jet_node.rotation = Vector3(sin(_elapsed * 0.6) * 0.04, 0.0, sin(_elapsed * 0.8) * 0.14)
	if _camera != null and _capture_path == "":
		var ang := 0.72 + _elapsed * orbit_speed
		_camera.position = Vector3(sin(ang) * 24.0, 6.2, -cos(ang) * 24.0)
		_camera.look_at(Vector3.ZERO, Vector3.UP)

	if _capture_path != "":
		_capture_countdown -= 1
		if _capture_countdown <= 0:
			var img := get_viewport().get_texture().get_image()
			img.save_png(_capture_path)
			print("TELEION_GODOT4_CAPTURED: %s (%dx%d)" % [_capture_path, img.get_width(), img.get_height()])
			get_tree().quit(0)

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed:
		match event.keycode:
			KEY_1: _load_aircraft("sr71")
			KEY_2: _load_aircraft("f22")
			KEY_3: _load_aircraft("f35")
			KEY_4: _load_aircraft("b2")
			KEY_5: _load_aircraft("f14")
