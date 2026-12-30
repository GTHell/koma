package com.metallic.chiaki.session

import android.content.Context
import android.hardware.*
import android.util.Log
import android.view.*
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.OnLifecycleEvent
import com.metallic.chiaki.common.Preferences
import com.metallic.chiaki.lib.ControllerState
import kotlin.math.hypot
import kotlin.math.pow

class StreamInput(val context: Context, val preferences: Preferences)
{
	var controllerStateChangedCallback: ((ControllerState) -> Unit)? = null

	private var stickCurveLogged = false

	/**
	 * Radial stick shaping, identical to the stickd evdev shim profile tuned on the Retroid
	 * Pocket Flip 2: deadzone, gamma, output floor (inner) and outer scale, applied in polar
	 * form so a diagonal stays at the same magnitude as a cardinal push.
	 *   r  = hypot(x, y)
	 *   r <= deadzone -> 0
	 *   u  = ((r - deadzone) / (1 - deadzone)) ** gamma
	 *   u  = inner + u * (1 - inner) * outerscale
	 *   out = (x, y) * (u / r)
	 */
	private fun shapeStick(x: Float, y: Float, deadzone: Float, gamma: Float, inner: Float, outerscale: Float): FloatArray
	{
		val r = hypot(x, y)
		if(r <= deadzone)
			return floatArrayOf(0f, 0f)
		val t = ((r - deadzone) / (1f - deadzone)).coerceAtMost(1f)
		val u = inner + t.pow(gamma) * (1f - inner) * outerscale
		val s = u / r
		return floatArrayOf((x * s).coerceIn(-1f, 1f), (y * s).coerceIn(-1f, 1f))
	}

	val controllerState: ControllerState get()
	{
		val controllerState = sensorControllerState or keyControllerState or motionControllerState

		val windowManager = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
		@Suppress("DEPRECATION")
		when(windowManager.defaultDisplay.rotation)
		{
			Surface.ROTATION_90 -> {
				controllerState.accelX *= -1.0f
				controllerState.accelZ *= -1.0f
				controllerState.gyroX *= -1.0f
				controllerState.gyroZ *= -1.0f
				controllerState.orientX *= -1.0f
				controllerState.orientZ *= -1.0f
			}
			else -> {}
		}

		// ANALOG TRIGGERS: the analog axis always wins over the digital key path.
		// Some controllers report a trigger BOTH as an axis and as KEYCODE_BUTTON_L2/R2; the
		// key goes DOWN as soon as the physical trigger crosses its digital threshold and
		// carries 255, and the ButtonView/touch path can also hold 255. Taking max() with that
		// pinned the value at full speed for the rest of the squeeze (the 'trigger is 0 or 1'
		// bug: half squeeze drove full throttle). The axis is authoritative whenever this
		// frame HAS an axis sample for that trigger.
		// Analog axis wins where the pad has one: the key path already refuses to write when
		// hasAxis is set, so this assignment is what makes a half squeeze a half squeeze.
		if(motionControllerState.l2HasAxis)
			controllerState.l2State = motionControllerState.l2State
		if(motionControllerState.r2HasAxis)
			controllerState.r2State = motionControllerState.r2State

		return controllerState or touchControllerState
	}

	private val sensorControllerState = ControllerState() // from Motion Sensors
	private val keyControllerState = ControllerState() // from KeyEvents
	private val motionControllerState = ControllerState() // from MotionEvents
	var touchControllerState = ControllerState()
		set(value)
		{
			field = value
			controllerStateUpdated()
		}

	private val swapCrossMoon = preferences.swapCrossMoon

	private val sensorEventListener = object: SensorEventListener {
		override fun onSensorChanged(event: SensorEvent)
		{
			when(event.sensor.type)
			{
				Sensor.TYPE_ACCELEROMETER -> {
					sensorControllerState.accelX = event.values[1] / SensorManager.GRAVITY_EARTH
					sensorControllerState.accelY = event.values[2] / SensorManager.GRAVITY_EARTH
					sensorControllerState.accelZ = event.values[0] / SensorManager.GRAVITY_EARTH
				}
				Sensor.TYPE_GYROSCOPE -> {
					sensorControllerState.gyroX = event.values[1]
					sensorControllerState.gyroY = event.values[2]
					sensorControllerState.gyroZ = event.values[0]
				}
				Sensor.TYPE_ROTATION_VECTOR -> {
					val q = floatArrayOf(0f, 0f, 0f, 0f)
					SensorManager.getQuaternionFromVector(q, event.values)
					sensorControllerState.orientX = q[2]
					sensorControllerState.orientY = q[3]
					sensorControllerState.orientZ = q[1]
					sensorControllerState.orientW = q[0]
				}
				else -> return
			}
			controllerStateUpdated()
		}

		override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) {}
	}

	private val motionLifecycleObserver = object: LifecycleObserver {
		@OnLifecycleEvent(Lifecycle.Event.ON_RESUME)
		fun onResume()
		{
			val samplingPeriodUs = 4000
			val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
			listOfNotNull(
				sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER),
				sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE),
				sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
			).forEach {
				sensorManager.registerListener(sensorEventListener, it, samplingPeriodUs)
			}
		}

		@OnLifecycleEvent(Lifecycle.Event.ON_PAUSE)
		fun onPause()
		{
			val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
			sensorManager.unregisterListener(sensorEventListener)
		}
	}

	fun observe(lifecycleOwner: LifecycleOwner)
	{
		if(preferences.motionEnabled)
			lifecycleOwner.lifecycle.addObserver(motionLifecycleObserver)
	}

	private fun controllerStateUpdated()
	{
		controllerStateChangedCallback?.let { it(controllerState) }
	}

	fun dispatchKeyEvent(event: KeyEvent): Boolean
	{
		//Log.i("StreamSession", "key event $event")
		if(event.action != KeyEvent.ACTION_DOWN && event.action != KeyEvent.ACTION_UP)
			return false

		when(event.keyCode)
		{
			KeyEvent.KEYCODE_BUTTON_L2 -> {
				// If the pad reports L2 as an ANALOG AXIS, the key is only the digital threshold
				// crossing: writing 255 here pinned every squeeze to full throttle because the
				// merge is max(). Leave the axis value in charge.
				if(!motionControllerState.l2HasAxis)
					keyControllerState.l2State = if(event.action == KeyEvent.ACTION_DOWN) UByte.MAX_VALUE else 0U
				return true
			}
			KeyEvent.KEYCODE_BUTTON_R2 -> {
				if(!motionControllerState.r2HasAxis)
					keyControllerState.r2State = if(event.action == KeyEvent.ACTION_DOWN) UByte.MAX_VALUE else 0U
				return true
			}
		}

		val buttonMask: UInt = when(event.keyCode)
		{
			// dpad handled by MotionEvents
			//KeyEvent.KEYCODE_DPAD_LEFT -> ControllerState.BUTTON_DPAD_LEFT
			//KeyEvent.KEYCODE_DPAD_RIGHT -> ControllerState.BUTTON_DPAD_RIGHT
			//KeyEvent.KEYCODE_DPAD_UP -> ControllerState.BUTTON_DPAD_UP
			//KeyEvent.KEYCODE_DPAD_DOWN -> ControllerState.BUTTON_DPAD_DOWN
			KeyEvent.KEYCODE_BUTTON_A -> if(swapCrossMoon) ControllerState.BUTTON_MOON else ControllerState.BUTTON_CROSS
			KeyEvent.KEYCODE_BUTTON_B -> if(swapCrossMoon) ControllerState.BUTTON_CROSS else ControllerState.BUTTON_MOON
			KeyEvent.KEYCODE_BUTTON_X -> if(swapCrossMoon) ControllerState.BUTTON_PYRAMID else ControllerState.BUTTON_BOX
			KeyEvent.KEYCODE_BUTTON_Y -> if(swapCrossMoon) ControllerState.BUTTON_BOX else ControllerState.BUTTON_PYRAMID
			KeyEvent.KEYCODE_BUTTON_L1 -> ControllerState.BUTTON_L1
			KeyEvent.KEYCODE_BUTTON_R1 -> ControllerState.BUTTON_R1
			KeyEvent.KEYCODE_BUTTON_THUMBL -> ControllerState.BUTTON_L3
			KeyEvent.KEYCODE_BUTTON_THUMBR -> ControllerState.BUTTON_R3
			KeyEvent.KEYCODE_BUTTON_SELECT -> ControllerState.BUTTON_SHARE
			KeyEvent.KEYCODE_BUTTON_START -> ControllerState.BUTTON_OPTIONS
			KeyEvent.KEYCODE_BUTTON_C -> ControllerState.BUTTON_PS
			KeyEvent.KEYCODE_BUTTON_MODE -> ControllerState.BUTTON_PS
			else -> return false
		}

		keyControllerState.buttons = keyControllerState.buttons.run {
			when(event.action)
			{
				KeyEvent.ACTION_DOWN -> this or buttonMask
				KeyEvent.ACTION_UP -> this and buttonMask.inv()
				else -> this
			}
		}

		controllerStateUpdated()
		return true
	}

	fun onGenericMotionEvent(event: MotionEvent): Boolean
	{
		if(event.source and InputDevice.SOURCE_CLASS_JOYSTICK != InputDevice.SOURCE_CLASS_JOYSTICK)
			return false
		fun Float.signedAxis() = (this * Short.MAX_VALUE).toInt().toShort()
		fun Float.unsignedAxis() = (this * UByte.MAX_VALUE.toFloat()).toUInt().toUByte()
		var leftX = event.getAxisValue(MotionEvent.AXIS_X)
		var leftY = event.getAxisValue(MotionEvent.AXIS_Y)
		var rightX = event.getAxisValue(MotionEvent.AXIS_Z)
		var rightY = event.getAxisValue(MotionEvent.AXIS_RZ)
		// Flip 2 stick response curve: the same radial profile as the stickd evdev shim tuned
		// on this device (deadzone 0.0, gamma 0.8, inner 0.27, outerscale 1.0). Shaped here,
		// before quantising, so only the physical controller is affected — the touch overlay
		// writes its own values and is merged later in `controllerState`.
		if(preferences.stickCurveEnabled) {
			val shapedLeft = shapeStick(leftX, leftY, preferences.stickCurveDeadzone,
				preferences.stickCurveGamma, preferences.stickCurveInner, preferences.stickCurveOuterscale)
			leftX = shapedLeft[0]
			leftY = shapedLeft[1]
			val shapedRight = shapeStick(rightX, rightY, preferences.stickCurveDeadzone,
				preferences.stickCurveGamma, preferences.stickCurveInner, preferences.stickCurveOuterscale)
			rightX = shapedRight[0]
			rightY = shapedRight[1]
			if(!stickCurveLogged) {
				stickCurveLogged = true
				Log.i("StreamInput", "stick curve: inner=${preferences.stickCurveInner} gamma=${preferences.stickCurveGamma} deadzone=${preferences.stickCurveDeadzone} outerscale=${preferences.stickCurveOuterscale}")
			}
		}
		motionControllerState.leftX = leftX.signedAxis()
		motionControllerState.leftY = leftY.signedAxis()
		motionControllerState.rightX = rightX.signedAxis()
		motionControllerState.rightY = rightY.signedAxis()
		// Triggers: several pads report them on AXIS_LTRIGGER/RTRIGGER, others (racing wheels,
		// many gamepads in XInput mode) on AXIS_BRAKE/AXIS_GAS. Read both and take whichever
		// the device actually populates - reading only the first pair left those pads dead.
		// The analog value is NOT forced every frame: a generic-motion event that carries no
		// trigger data must not zero a held trigger, so the value is only taken when the
		// device reports a trigger axis at all (hasAxis), or the key path had it above 0.
		val l2Axis = event.getAxisValue(MotionEvent.AXIS_LTRIGGER)
		val r2Axis = event.getAxisValue(MotionEvent.AXIS_RTRIGGER)
		val brakeAxis = event.getAxisValue(MotionEvent.AXIS_BRAKE)
		val gasAxis = event.getAxisValue(MotionEvent.AXIS_GAS)
		val l2Val = maxOf(l2Axis, brakeAxis)
		val r2Val = maxOf(r2Axis, gasAxis)
		// Only claim axis authority when this event really carries a trigger sample. A device
		// that reports triggers purely as buttons (KEYCODE_BUTTON_L2) must keep working.
		val l2Has = l2Val > 0.0f || motionControllerState.l2HasAxis
		val r2Has = r2Val > 0.0f || motionControllerState.r2HasAxis
		if(l2Has) {
			motionControllerState.l2State = l2Val.unsignedAxis()
			motionControllerState.l2HasAxis = true
		}
		if(r2Has) {
			motionControllerState.r2State = r2Val.unsignedAxis()
			motionControllerState.r2HasAxis = true
		}
		motionControllerState.buttons = motionControllerState.buttons.let {
			val dpadX = event.getAxisValue(MotionEvent.AXIS_HAT_X)
			val dpadY = event.getAxisValue(MotionEvent.AXIS_HAT_Y)
			val dpadButtons =
				(if(dpadX > 0.5f) ControllerState.BUTTON_DPAD_RIGHT else 0U) or
						(if(dpadX < -0.5f) ControllerState.BUTTON_DPAD_LEFT else 0U) or
						(if(dpadY > 0.5f) ControllerState.BUTTON_DPAD_DOWN else 0U) or
						(if(dpadY < -0.5f) ControllerState.BUTTON_DPAD_UP else 0U)
			it and (ControllerState.BUTTON_DPAD_RIGHT or
					ControllerState.BUTTON_DPAD_LEFT or
					ControllerState.BUTTON_DPAD_DOWN or
					ControllerState.BUTTON_DPAD_UP).inv() or
					dpadButtons
		}
		//Log.i("StreamSession", "motionEvent => $motionControllerState")
		controllerStateUpdated()
		return true
	}
}