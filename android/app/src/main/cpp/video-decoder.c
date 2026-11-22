// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#include "video-decoder.h"

#include <jni.h>

#include <media/NdkMediaCodec.h>
#include <media/NdkMediaFormat.h>
#include <android/native_window_jni.h>

#include <string.h>
#include <time.h>

#define INPUT_BUFFER_TIMEOUT_MS 10

static void *android_chiaki_video_decoder_output_thread_func(void *user);

/*
 * MediaCodec timestamps are microseconds. The upstream code queues buffers with
 * `decoder->timestamp_cur++`, i.e. 0, 1, 2, ... microseconds, under a comment claiming
 * "for maximum realtime". Any nonzero vsync/pacing delay the queue applies is therefore
 * multiplied by a time base 10^6 too small, and presentation cannot be aligned to a clock
 * at all. Use CLOCK_MONOTONIC, which is what the rest of the pipeline measures against.
 */
static int64_t now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

ChiakiErrorCode android_chiaki_video_decoder_init(AndroidChiakiVideoDecoder *decoder, ChiakiLog *log, int32_t target_width, int32_t target_height, ChiakiCodec codec)
{
	decoder->log = log;
	decoder->codec = NULL;
	decoder->timestamp_cur = 0;
	decoder->target_width = target_width;
	decoder->target_height = target_height;
	decoder->target_codec = codec;
	decoder->shutdown_output = false;
	return chiaki_mutex_init(&decoder->codec_mutex, false);
}

static void kill_decoder(AndroidChiakiVideoDecoder *decoder)
{
	chiaki_mutex_lock(&decoder->codec_mutex);
	decoder->shutdown_output = true;
	ssize_t codec_buf_index = AMediaCodec_dequeueInputBuffer(decoder->codec, 1000);
	if(codec_buf_index >= 0)
	{
		CHIAKI_LOGI(decoder->log, "Video Decoder sending EOS buffer");
		AMediaCodec_queueInputBuffer(decoder->codec, (size_t)codec_buf_index, 0, 0, (uint64_t)now_us(), AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);
		AMediaCodec_stop(decoder->codec);
		chiaki_mutex_unlock(&decoder->codec_mutex);
		chiaki_thread_join(&decoder->output_thread, NULL);
	}
	else
	{
		CHIAKI_LOGE(decoder->log, "Failed to get input buffer for shutting down Video Decoder!");
		AMediaCodec_stop(decoder->codec);
		chiaki_mutex_unlock(&decoder->codec_mutex);
	}
	AMediaCodec_delete(decoder->codec);
	decoder->codec = NULL;
	decoder->shutdown_output = false;
}

void android_chiaki_video_decoder_fini(AndroidChiakiVideoDecoder *decoder)
{
	if(decoder->codec)
		kill_decoder(decoder);
	chiaki_mutex_fini(&decoder->codec_mutex);
}

/*
 * Create and start the codec. Must be called with codec_mutex held and no codec running.
 * Buffer-source mode (frame_sink set): configured without a window, ByteBuffer output.
 */
static bool create_codec(AndroidChiakiVideoDecoder *decoder)
{
	const bool buffer_mode = decoder->frame_sink != NULL;
	const char *mime = chiaki_codec_is_h265(decoder->target_codec) ? "video/hevc" : "video/avc";
	CHIAKI_LOGI(decoder->log, "Initializing decoder with mime %s (%s mode)",
		mime, buffer_mode ? "buffer" : "surface");

	decoder->codec = AMediaCodec_createDecoderByType(mime);
	if(!decoder->codec)
	{
		CHIAKI_LOGE(decoder->log, "Failed to create AMediaCodec for mime type %s", mime);
		return false;
	}

	AMediaFormat *format = AMediaFormat_new();
	AMediaFormat_setString(format, AMEDIAFORMAT_KEY_MIME, mime);
	AMediaFormat_setInt32(format, AMEDIAFORMAT_KEY_WIDTH, decoder->target_width);
	AMediaFormat_setInt32(format, AMEDIAFORMAT_KEY_HEIGHT, decoder->target_height);
#if __ANDROID_API__ >= 30
	/*
	 * Ask the codec for its low-latency mode. Upstream never sets this, so the decoder runs
	 * its default buffered pipeline; PxPlay-class clients pull this knob and it is the
	 * decoder-side half of the latency gap. Harmless when the codec ignores it.
	 */
	AMediaFormat_setInt32(format, AMEDIAFORMAT_KEY_LOW_LATENCY, 1);
#endif

	media_status_t r = AMediaCodec_configure(decoder->codec, format, buffer_mode ? NULL : decoder->window, NULL, 0);
	if(r != AMEDIA_OK)
	{
		CHIAKI_LOGE(decoder->log, "AMediaCodec_configure() failed: %d", (int)r);
		AMediaFormat_delete(format);
		AMediaCodec_delete(decoder->codec);
		decoder->codec = NULL;
		return false;
	}

	r = AMediaCodec_start(decoder->codec);
	AMediaFormat_delete(format);
	if(r != AMEDIA_OK)
	{
		CHIAKI_LOGE(decoder->log, "AMediaCodec_start() failed: %d", (int)r);
		AMediaCodec_delete(decoder->codec);
		decoder->codec = NULL;
		return false;
	}

	ChiakiErrorCode err = chiaki_thread_create(&decoder->output_thread, android_chiaki_video_decoder_output_thread_func, decoder);
	if(err != CHIAKI_ERR_SUCCESS)
	{
		CHIAKI_LOGE(decoder->log, "Failed to create output thread for AMediaCodec");
		AMediaCodec_delete(decoder->codec);
		decoder->codec = NULL;
		return false;
	}
	return true;
}

void android_chiaki_video_decoder_set_surface(AndroidChiakiVideoDecoder *decoder, JNIEnv *env, jobject surface)
{
	chiaki_mutex_lock(&decoder->codec_mutex);

	if(!surface)
	{
		if(decoder->codec)
		{
			kill_decoder(decoder);
			CHIAKI_LOGI(decoder->log, "Decoder shut down after surface was removed");
		}
		goto beach;
	}

	if(decoder->frame_sink)
	{
		// Buffer-source mode owns the codec; a surface would fight it.
		CHIAKI_LOGW(decoder->log, "Ignoring decoder surface: frame sink (buffer mode) is active");
		goto beach;
	}

	if(decoder->codec)
	{
#if __ANDROID_API__ >= 23
		CHIAKI_LOGI(decoder->log, "Video decoder already initialized, swapping surface");
		ANativeWindow *new_window = surface ? ANativeWindow_fromSurface(env, surface) : NULL;
		AMediaCodec_setOutputSurface(decoder->codec, new_window);
		ANativeWindow_release(decoder->window);
		decoder->window = new_window;
#else
		CHIAKI_LOGE(decoder->log, "Video Decoder already initialized");
#endif
		goto beach;
	}

	decoder->window = ANativeWindow_fromSurface(env, surface);

	if(!create_codec(decoder))
	{
		ANativeWindow_release(decoder->window);
		decoder->window = NULL;
	}

beach:
	chiaki_mutex_unlock(&decoder->codec_mutex);
}

void android_chiaki_video_decoder_set_frame_sink(AndroidChiakiVideoDecoder *decoder,
	void (*sink)(void *user, const uint8_t *data, size_t size,
		int width, int height, int stride, int slice_height, int color_format,
		int64_t pts_us),
	void *user)
{
	chiaki_mutex_lock(&decoder->codec_mutex);
	decoder->frame_sink = sink;
	decoder->sink_user = user;
	if(decoder->codec)
	{
		// Already running in surface mode; the sink takes effect on the next stream.
		chiaki_mutex_unlock(&decoder->codec_mutex);
		return;
	}
	create_codec(decoder);
	chiaki_mutex_unlock(&decoder->codec_mutex);
}

bool android_chiaki_video_decoder_video_sample(uint8_t *buf, size_t buf_size, int32_t frames_lost, bool frame_recovered, void *user)
{
	bool r = true;
	AndroidChiakiVideoDecoder *decoder = user;
	chiaki_mutex_lock(&decoder->codec_mutex);

	if(!decoder->codec)
	{
		CHIAKI_LOGE(decoder->log, "Received video data, but decoder is not initialized!");
		goto beach;
	}

	while(buf_size > 0)
	{
		ssize_t codec_buf_index = AMediaCodec_dequeueInputBuffer(decoder->codec, INPUT_BUFFER_TIMEOUT_MS * 1000);
		if(codec_buf_index < 0)
		{
			CHIAKI_LOGE(decoder->log, "Failed to get input buffer");
			r = false;
			goto beach;
		}

		size_t codec_buf_size;
		uint8_t *codec_buf = AMediaCodec_getInputBuffer(decoder->codec, (size_t)codec_buf_index, &codec_buf_size);
		size_t codec_sample_size = buf_size;
		if(codec_sample_size > codec_buf_size)
		{
			//CHIAKI_LOGD(decoder->log, "Sample is bigger than buffer, splitting");
			codec_sample_size = codec_buf_size;
		}
		memcpy(codec_buf, buf, codec_sample_size);
		media_status_t r = AMediaCodec_queueInputBuffer(decoder->codec, (size_t)codec_buf_index, 0, codec_sample_size, (uint64_t)now_us(), 0);
		if(r != AMEDIA_OK)
		{
			CHIAKI_LOGE(decoder->log, "AMediaCodec_queueInputBuffer() failed: %d", (int)r);
		}
		buf += codec_sample_size;
		buf_size -= codec_sample_size;

	}

beach:
	chiaki_mutex_unlock(&decoder->codec_mutex);
	return r;
}

static void *android_chiaki_video_decoder_output_thread_func(void *user)
{
	AndroidChiakiVideoDecoder *decoder = user;

	while(1)
	{
		AMediaCodecBufferInfo info;
		ssize_t status = AMediaCodec_dequeueOutputBuffer(decoder->codec, &info, -1);
		if(status == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED)
		{
			// First report of the codec's real output geometry. Cache it: the frame sink
			// needs the linear layout (stride/slice-height/color-format) of every frame.
			AMediaFormat *fmt = AMediaCodec_getOutputFormat(decoder->codec);
			AMediaFormat_getInt32(fmt, AMEDIAFORMAT_KEY_WIDTH, &decoder->out_width);
			AMediaFormat_getInt32(fmt, AMEDIAFORMAT_KEY_HEIGHT, &decoder->out_height);
			AMediaFormat_getInt32(fmt, AMEDIAFORMAT_KEY_STRIDE, &decoder->out_stride);
			AMediaFormat_getInt32(fmt, AMEDIAFORMAT_KEY_SLICE_HEIGHT, &decoder->out_slice_height);
			AMediaFormat_getInt32(fmt, AMEDIAFORMAT_KEY_COLOR_FORMAT, &decoder->out_color_format);
			AMediaFormat_delete(fmt);
			CHIAKI_LOGI(decoder->log, "Decoder output format: %dx%d stride=%d slice-height=%d color-format=0x%x",
				decoder->out_width, decoder->out_height, decoder->out_stride,
				decoder->out_slice_height, decoder->out_color_format);
			continue;
		}
		else if(status == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED)
		{
			continue;
		}
		if(status >= 0)
		{
			if(decoder->frame_sink && info.size > 0 && decoder->out_width > 0)
			{
				size_t cap = 0;
				uint8_t *buf = AMediaCodec_getOutputBuffer(decoder->codec, (size_t)status, &cap);
				if(buf)
					decoder->frame_sink(decoder->sink_user, buf, info.size,
						decoder->out_width, decoder->out_height, decoder->out_stride,
						decoder->out_slice_height, decoder->out_color_format,
						(int64_t)info.presentationTimeUs);
			}
			AMediaCodec_releaseOutputBuffer(decoder->codec, (size_t)status,
				!decoder->frame_sink && info.size != 0);
			if(info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM)
			{
				CHIAKI_LOGI(decoder->log, "AMediaCodec reported EOS");
				break;
			}
		}
		else
		{
			chiaki_mutex_lock(&decoder->codec_mutex);
			bool shutdown = decoder->shutdown_output;
			chiaki_mutex_unlock(&decoder->codec_mutex);
			if(shutdown)
			{
				CHIAKI_LOGI(decoder->log, "Video Decoder Output Thread detected shutdown after reported error");
				break;
			}
		}
	}

	CHIAKI_LOGI(decoder->log, "Video Decoder Output Thread exiting");

	return NULL;
}