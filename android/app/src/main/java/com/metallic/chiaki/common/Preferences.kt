// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

package com.metallic.chiaki.common

import android.content.Context
import android.content.SharedPreferences
import androidx.annotation.StringRes
import androidx.preference.PreferenceManager
import com.metallic.chiaki.R
import com.metallic.chiaki.lib.Codec
import com.metallic.chiaki.lib.ConnectVideoProfile
import com.metallic.chiaki.lib.VideoFPSPreset
import com.metallic.chiaki.lib.VideoResolutionPreset
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.max
import kotlin.math.min
import com.metallic.chiaki.stream.FrameGenMethod

class Preferences(context: Context)
{
	enum class Resolution(val value: String, @StringRes val title: Int, val preset: VideoResolutionPreset)
	{
		RES_360P("360p", R.string.preferences_resolution_title_360p, VideoResolutionPreset.RES_360P),
		RES_540P("540p", R.string.preferences_resolution_title_540p, VideoResolutionPreset.RES_540P),
		RES_720P("720p", R.string.preferences_resolution_title_720p, VideoResolutionPreset.RES_720P),
		RES_1080P("1080p", R.string.preferences_resolution_title_1080p, VideoResolutionPreset.RES_1080P),
	}

	enum class FPS(val value: String, @StringRes val title: Int, val preset: VideoFPSPreset)
	{
		FPS_30("30", R.string.preferences_fps_title_30, VideoFPSPreset.FPS_30),
		FPS_60("60", R.string.preferences_fps_title_60, VideoFPSPreset.FPS_60)
	}

	enum class Codec(val value: String, @StringRes val title: Int, val codec: com.metallic.chiaki.lib.Codec)
	{
		CODEC_H264("h264", R.string.preferences_codec_title_h264, com.metallic.chiaki.lib.Codec.CODEC_H264),
		CODEC_H265("h265", R.string.preferences_codec_title_h265, com.metallic.chiaki.lib.Codec.CODEC_H265)
	}

	companion object
	{
		val resolutionDefault = Resolution.RES_720P
		val resolutionAll = Resolution.values()
		val fpsDefault = FPS.FPS_60
		val fpsAll = FPS.values()
		val codecDefault = Codec.CODEC_H265
		val codecAll = Codec.values()
	}

	private val sharedPreferences = PreferenceManager.getDefaultSharedPreferences(context)
	private val sharedPreferenceChangeListener = SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
		when(key)
		{
			resolutionKey -> _bitrateAutoFlow.value = bitrateAuto
		}
	}.also { sharedPreferences.registerOnSharedPreferenceChangeListener(it) }

	private val resources = context.resources

	val discoveryEnabledKey get() = resources.getString(R.string.preferences_discovery_enabled_key)
	var discoveryEnabled
		get() = sharedPreferences.getBoolean(discoveryEnabledKey, true)
		set(value) { sharedPreferences.edit().putBoolean(discoveryEnabledKey, value).apply() }

	val onScreenControlsEnabledKey get() = resources.getString(R.string.preferences_on_screen_controls_enabled_key)
	var onScreenControlsEnabled
		get() = sharedPreferences.getBoolean(onScreenControlsEnabledKey, true)
		set(value) { sharedPreferences.edit().putBoolean(onScreenControlsEnabledKey, value).apply() }

	val touchpadOnlyEnabledKey get() = resources.getString(R.string.preferences_touchpad_only_enabled_key)
	var touchpadOnlyEnabled
		get() = sharedPreferences.getBoolean(touchpadOnlyEnabledKey, false)
		set(value) { sharedPreferences.edit().putBoolean(touchpadOnlyEnabledKey, value).apply() }

	val rumbleEnabledKey get() = resources.getString(R.string.preferences_rumble_enabled_key)
	var rumbleEnabled
		get() = sharedPreferences.getBoolean(rumbleEnabledKey, true)
		set(value) { sharedPreferences.edit().putBoolean(rumbleEnabledKey, value).apply() }

	val motionEnabledKey get() = resources.getString(R.string.preferences_motion_enabled_key)
	var motionEnabled
		get() = sharedPreferences.getBoolean(motionEnabledKey, true)
		set(value) { sharedPreferences.edit().putBoolean(motionEnabledKey, value).apply() }

	val buttonHapticEnabledKey get() = resources.getString(R.string.preferences_button_haptic_enabled_key)
	var buttonHapticEnabled
		get() = sharedPreferences.getBoolean(buttonHapticEnabledKey, true)
		set(value) { sharedPreferences.edit().putBoolean(buttonHapticEnabledKey, value).apply() }

	val logVerboseKey get() = resources.getString(R.string.preferences_log_verbose_key)
	var logVerbose
		get() = sharedPreferences.getBoolean(logVerboseKey, false)
		set(value) { sharedPreferences.edit().putBoolean(logVerboseKey, value).apply() }

	val swapCrossMoonKey get() = resources.getString(R.string.preferences_swap_cross_moon_key)
	var swapCrossMoon
		get() = sharedPreferences.getBoolean(swapCrossMoonKey, false)
		set(value) { sharedPreferences.edit().putBoolean(swapCrossMoonKey, value).apply() }

	// --- Flip 2 stick response curve ---
	// Same radial profile as the stickd evdev shim tuned on the Retroid Pocket Flip 2:
	// deadzone 0.0, gamma 0.8, inner 0.27, outerscale 1.0. Applied to the physical pad's sticks
	// in StreamInput before quantising; the touch overlay path is untouched.
	val stickCurveEnabledKey get() = resources.getString(R.string.preferences_stick_curve_enabled_key)
	var stickCurveEnabled
		get() = sharedPreferences.getBoolean(stickCurveEnabledKey, true)
		set(value) { sharedPreferences.edit().putBoolean(stickCurveEnabledKey, value).apply() }

	/** Centre slop ignored before the curve, percent 0..40. */
	val stickCurveDeadzoneKey get() = resources.getString(R.string.preferences_stick_curve_deadzone_key)
	var stickCurveDeadzonePercent: Int
		get() = sharedPreferences.getInt(stickCurveDeadzoneKey, 0).coerceIn(0, 40)
		set(value) { sharedPreferences.edit().putInt(stickCurveDeadzoneKey, value.coerceIn(0, 40)).apply() }
	val stickCurveDeadzone get() = stickCurveDeadzonePercent / 100f

	/** Mid-stroke exponent, percent 50..150 (100 = linear). */
	val stickCurveGammaKey get() = resources.getString(R.string.preferences_stick_curve_gamma_key)
	var stickCurveGammaPercent: Int
		get() = sharedPreferences.getInt(stickCurveGammaKey, 80).coerceIn(50, 150)
		set(value) { sharedPreferences.edit().putInt(stickCurveGammaKey, value.coerceIn(50, 150)).apply() }
	val stickCurveGamma get() = stickCurveGammaPercent / 100f

	/** Output floor the moment the stick leaves centre, percent 0..40. */
	val stickCurveInnerKey get() = resources.getString(R.string.preferences_stick_curve_inner_key)
	var stickCurveInnerPercent: Int
		get() = sharedPreferences.getInt(stickCurveInnerKey, 27).coerceIn(0, 40)
		set(value) { sharedPreferences.edit().putInt(stickCurveInnerKey, value.coerceIn(0, 40)).apply() }
	val stickCurveInner get() = stickCurveInnerPercent / 100f

	/** Speed at full deflection. Fixed at 1.0: the tuned profile never moved it. */
	val stickCurveOuterscale get() = 1.0f

	val resolutionKey get() = resources.getString(R.string.preferences_resolution_key)
	var resolution
		get() = sharedPreferences.getString(resolutionKey, resolutionDefault.value)?.let { value ->
			Resolution.values().firstOrNull { it.value == value }
		} ?: resolutionDefault
		set(value) { sharedPreferences.edit().putString(resolutionKey, value.value).apply() }

	val fpsKey get() = resources.getString(R.string.preferences_fps_key)
	var fps
		get() = sharedPreferences.getString(fpsKey, fpsDefault.value)?.let { value ->
			FPS.values().firstOrNull { it.value == value }
		}  ?: fpsDefault
		set(value) { sharedPreferences.edit().putString(fpsKey, value.value).apply() }

	fun validateBitrate(bitrate: Int) = max(2000, min(50000, bitrate))
	val bitrateKey get() = resources.getString(R.string.preferences_bitrate_key)
	var bitrate
		get() = sharedPreferences.getInt(bitrateKey, 0).let { if(it == 0) null else validateBitrate(it) }
		set(value) { sharedPreferences.edit().putInt(bitrateKey, if(value != null) validateBitrate(value) else 0).apply() }
	val bitrateAuto get() = videoProfileDefaultBitrate.bitrate
	private val _bitrateAutoFlow by lazy { MutableStateFlow(bitrateAuto) }
	val bitrateAutoFlow: StateFlow<Int> get() = _bitrateAutoFlow.asStateFlow()

	val codecKey get() = resources.getString(R.string.preferences_codec_key)
	var codec
		get() = sharedPreferences.getString(codecKey, codecDefault.value)?.let { value ->
			Codec.values().firstOrNull { it.value == value }
		}  ?: codecDefault
		set(value) { sharedPreferences.edit().putString(codecKey, value.value).apply() }

	// --- Video post-processing (debangless deband + RCAS) ---
	val debandingEnabledKey get() = resources.getString(R.string.preferences_debanding_key)
	var debandingEnabled
		get() = sharedPreferences.getBoolean(debandingEnabledKey, false)
		set(value) { sharedPreferences.edit().putBoolean(debandingEnabledKey, value).apply() }

	/** RCAS sharpness, 0.0 (off) .. 1.0 (max). Stored as an int percent. */
	val sharpnessIntensityKey get() = resources.getString(R.string.preferences_sharpness_key)
	var sharpnessIntensity: Float
		get() = sharedPreferences.getInt(sharpnessIntensityKey, 0).toFloat() / 100f
		set(value) { sharedPreferences.edit().putInt(sharpnessIntensityKey, (value.coerceIn(0f, 1f) * 100f).toInt()).apply() }

	val debandQualityKey get() = resources.getString(R.string.preferences_deband_quality_key)
	var debandQuality: String
		get() = sharedPreferences.getString(debandQualityKey, null) ?: "FAST"
		set(value) { sharedPreferences.edit().putString(debandQualityKey, value).apply() }

	/**
	 * Optical-flow interpolation to 2x the stream rate (30 -> 60 fps).
	 *
	 * Mutually exclusive with [debandingEnabled] by design: both are fragment shaders over the
	 * same 1080p frames, and measured together they oversubscribe Adreno 650's texture pipe
	 * (deband 24 taps + interpolation 2 passes cannot both fit a 60 fps budget).
	 */
	/**
	 * Milestone 1 zero-copy Vulkan present path.
	 *
	 * Defaults to false: the plain SurfaceView path is proven to stream, while the Vulkan presenter
	 * is still unproven end-to-end. Opt in to test it, opt out to be safe.
	 */
	val vulkanPresentKey get() = resources.getString(R.string.preferences_vulkan_present_key)
	var vulkanPresent: Boolean
		get() = sharedPreferences.getBoolean(vulkanPresentKey, false)
		set(value) { sharedPreferences.edit().putBoolean(vulkanPresentKey, value).apply() }

	val frameGenMethodKey get() = resources.getString(R.string.preferences_frame_gen_method_key)

	/** Frame-generation method; null when the feature is off. */
	var frameGenMethod: FrameGenMethod?
		get() = FrameGenMethod.fromValue(
				sharedPreferences.getString(frameGenMethodKey, null))
		set(value) {
			sharedPreferences.edit().putString(frameGenMethodKey, value?.name).apply()
		}

	val frameGenEnabledKey get() = resources.getString(R.string.preferences_frame_gen_method_key)

	/** Sharpening strength x100 (0 off, 300 PxPlay-like). Applied to both real and synth. */
	val frameGenSharpKey get() = resources.getString(R.string.preferences_frame_gen_sharp_key)
	var frameGenSharp: Int
		get() = sharedPreferences.getString(frameGenSharpKey, "300")?.toIntOrNull() ?: 300
		set(value) { sharedPreferences.edit().putString(frameGenSharpKey, value.toString()).apply() }

	/** Keep the panel at 60 Hz through console stalls (extrapolation mode only). */
	val frameGenChaseKey get() = resources.getString(R.string.preferences_frame_gen_chase_key)
	var frameGenChase: Boolean
		get() = sharedPreferences.getBoolean(frameGenChaseKey, true)
		set(value) { sharedPreferences.edit().putBoolean(frameGenChaseKey, value).apply() }

	/** Debug: present reals on a fixed display phase (adds up to one interval of latency). */
	val frameGenGridlockKey get() = resources.getString(R.string.preferences_frame_gen_gridlock_key)
	var frameGenGridlock: Boolean
		get() = sharedPreferences.getBoolean(frameGenGridlockKey, false)
		set(value) { sharedPreferences.edit().putBoolean(frameGenGridlockKey, value).apply() }

	/** True only when a method that actually interpolates is selected (OFF is not enabled). */
	var frameGenEnabled: Boolean
		get() = frameGenMethod?.enabled ?: false
		set(value) { if (!value) frameGenMethod = FrameGenMethod.OFF }

	private val videoProfileDefaultBitrate get() = ConnectVideoProfile.preset(resolution.preset, fps.preset, codec.codec)
	val videoProfile get() = videoProfileDefaultBitrate.let {
		val bitrate = bitrate
		if(bitrate == null)
			it
		else
			it.copy(bitrate = bitrate)
	}
}
