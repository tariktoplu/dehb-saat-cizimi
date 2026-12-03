import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

class CdtAnalysisResult {
  final String status;
  final String? reason;
  final String? reasonText;
  final double? prob;
  final double threshold;
  final String? band;
  final String? bandText;
  final String detectorUsed;
  final double inferenceMs;
  final String? cropBase64;
  final List<Map<String, dynamic>> featureSummary;
  final String disclaimer;

  CdtAnalysisResult({
    required this.status,
    this.reason,
    this.reasonText,
    this.prob,
    required this.threshold,
    this.band,
    this.bandText,
    required this.detectorUsed,
    required this.inferenceMs,
    this.cropBase64,
    required this.featureSummary,
    required this.disclaimer,
  });

  factory CdtAnalysisResult.fromJson(Map<String, dynamic> json) {
    return CdtAnalysisResult(
      status: json['status'] as String,
      reason: json['reason'] as String?,
      reasonText: json['reason_text'] as String?,
      prob: (json['prob'] as num?)?.toDouble(),
      threshold: (json['threshold'] as num?)?.toDouble() ?? 0.5,
      band: json['band'] as String?,
      bandText: json['band_text'] as String?,
      detectorUsed: (json['detector_used'] as String?) ?? 'classic',
      inferenceMs: (json['inference_ms'] as num?)?.toDouble() ?? 0.0,
      cropBase64: json['crop_base64'] as String?,
      featureSummary: List<Map<String, dynamic>>.from(json['feature_summary'] ?? []),
      disclaimer: (json['disclaimer'] as String?) ?? '',
    );
  }
}

class CdtApiClient {
  final String baseUrl;
  CdtApiClient(this.baseUrl);

  Future<Map<String, dynamic>> health() async {
    final res = await http.get(Uri.parse('$baseUrl/api/v1/health'));
    if (res.statusCode != 200) {
      throw Exception('Sunucu sağlık kontrolü başarısız: ${res.statusCode}');
    }
    return jsonDecode(res.body) as Map<String, dynamic>;
  }

  Future<CdtAnalysisResult> analyzeImage(
    File imageFile, {
    String detector = 'classic',
    bool tta = false,
  }) async {
    final req = http.MultipartRequest('POST', Uri.parse('$baseUrl/api/v1/analyze'))
      ..fields['detector'] = detector
      ..fields['tta'] = tta.toString()
      ..fields['return_images'] = 'true'
      ..files.add(await http.MultipartFile.fromPath('file', imageFile.path));

    final streamed = await req.send();
    final res = await http.Response.fromStream(streamed);
    if (res.statusCode != 200) {
      throw Exception('Analiz hatası (${res.statusCode}): ${res.body}');
    }
    return CdtAnalysisResult.fromJson(jsonDecode(res.body) as Map<String, dynamic>);
  }
}
