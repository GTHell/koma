// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#ifndef CHIAKI_JNI_VIDEO_DECODER_H
#define CHIAKI_JNI_VIDEO_DECODER_H

#include <jni.h>

#include <chiaki/thread.h>
#include <chiaki/log.h>

typedef struct AMediaCodec AMediaCodec;
typedef struct ANativeWindow ANativeWindow;

typedef struct android_chiaki_video_decoder_t
{
	ChiakiLog *log;
	ChiakiMutex codec_mutex;
	AMediaCodec *codec;
	ANativeWindow *window;
	uint64_t timestamp_cur;
	ChiakiThread output_thread;
	bool shutdown_output;
	int32_t target_width;
	int32_t target_height;
	ChiakiCodec target_codec;
	/*
	 * Decoder buffer-source mode. When set before the codec is created, the codec is
	 * configured without a surface (ByteBuffer output) and every decoded frame is pushed
	 * straight to this callback with the linear YUV layout reported by the codec.
	 */
	void (*frame_sink)(void *user, const uint8_t *data, size_t size,
		int width, int height, int stride, int slice_height, int color_format,
		int64_t pts_us);
	void *sink_user;
	int out_width, out_height, out_stride, out_slice_height, out_color_format;
} AndroidChiakiVideoDecoder;

ChiakiErrorCode android_chiaki_video_decoder_init(AndroidChiakiVideoDecoder *decoder, ChiakiLog *log, int32_t target_width, int32_t target_height, ChiakiCodec codec);
void android_chiaki_video_decoder_fini(AndroidChiakiVideoDecoder *decoder);
void android_chiaki_video_decoder_set_surface(AndroidChiakiVideoDecoder *decoder, JNIEnv *env, jobject surface);
void android_chiaki_video_decoder_set_frame_sink(AndroidChiakiVideoDecoder *decoder,
	void (*sink)(void *user, const uint8_t *data, size_t size,
		int width, int height, int stride, int slice_height, int color_format,
		int64_t pts_us),
	void *user);
bool android_chiaki_video_decoder_video_sample(uint8_t *buf, size_t buf_size, int32_t frames_lost, bool frame_recovered, void *user);

#endif