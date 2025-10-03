using System;
using System.Net.Http;
using System.Text;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Microsoft.Extensions.Logging;

namespace PredictiveMaintenanceAPI.Services
{
    public class MLflowService
    {
        private readonly HttpClient _httpClient;
        private readonly ILogger<MLflowService> _logger;
        private readonly string _mlflowTrackingUri = "http://localhost:5000";

        public MLflowService(HttpClient httpClient, ILogger<MLflowService> logger)
        {
            _httpClient = httpClient;
            _httpClient.BaseAddress = new Uri(_mlflowTrackingUri);
            _logger = logger;
        }

        public async Task<string> CreateRunAsync(string experimentName = "Predictive-Maintenance")
        {
            string runId = $"local-run-{Guid.NewGuid()}";

            try
            {
                _logger.LogInformation("Creating MLflow run using default experiment");

                var runData = new
                {
                    experiment_id = "0",
                    start_time = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                    tags = new[]
                    {
                new { key = "mlflow.source.name", value = "PredictiveMaintenanceAPI" },
                new { key = "mlflow.source.type", value = "PROJECT" },
                new { key = "mlflow.runName", value = $"Prediction-{DateTime.UtcNow:yyyyMMdd-HHmmss}" }
            }
                };

                var json = JsonConvert.SerializeObject(runData);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _httpClient.PostAsync("/api/2.0/mlflow/runs/create", content);

                if (response.IsSuccessStatusCode)
                {
                    var responseContent = await response.Content.ReadAsStringAsync();
                    _logger.LogDebug("Raw MLflow response: {Response}", responseContent);

                    var runResponse = JsonConvert.DeserializeObject<RunResponse>(responseContent);

                    // Use run_uuid as the RunId (this is what MLflow actually uses)
                    if (!string.IsNullOrEmpty(runResponse?.run?.info?.run_uuid))
                    {
                        runId = runResponse.run.info.run_uuid;
                        _logger.LogInformation("Successfully created MLflow run: {RunId}", runId);
                    }
                    else if (!string.IsNullOrEmpty(runResponse?.run?.info?.run_id))
                    {
                        // Fallback to run_id if run_uuid is not available
                        runId = runResponse.run.info.run_id;
                        _logger.LogInformation("Successfully created MLflow run (using run_id): {RunId}", runId);
                    }
                    else
                    {
                        _logger.LogWarning("MLflow returned null RunId. Response: {Response}", responseContent);
                    }
                }
                else
                {
                    var errorContent = await response.Content.ReadAsStringAsync();
                    _logger.LogError("Failed to create MLflow run. Status: {StatusCode}, Error: {Error}",
                        response.StatusCode, errorContent);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error creating MLflow run");
            }

            return runId;
        }

        public async Task LogPredictionAsync(string runId, object machineData, PredictionResult result)
        {
            // Only log to MLflow if it's a real run ID (not a local fallback)
            if (!runId.StartsWith("local-run-"))
            {
                try
                {
                    // Log failure probability metric
                    await LogMetricAsync(runId, "failure_probability", result.Probability);
                    await LogMetricAsync(runId, "prediction_timestamp", DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());

                    // Log machine parameters
                    if (machineData != null)
                    {
                        var dataType = machineData.GetType();
                        foreach (var property in dataType.GetProperties())
                        {
                            var value = property.GetValue(machineData);
                            if (value != null)
                            {
                                await LogParameterAsync(runId, property.Name, value.ToString());
                            }
                        }
                    }

                    _logger.LogInformation("Successfully logged prediction to MLflow run: {RunId}", runId);
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Error logging prediction to MLflow run: {RunId}", runId);
                }
            }
            else
            {
                _logger.LogWarning("Using local run ID, skipping MLflow logging: {RunId}", runId);
            }
        }

        private async Task LogMetricAsync(string runId, string key, double value)
        {
            try
            {
                var metricData = new
                {
                    run_id = runId,
                    key = key,
                    value = value,
                    timestamp = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),
                    step = 0
                };

                var json = JsonConvert.SerializeObject(metricData);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _httpClient.PostAsync("/api/2.0/mlflow/runs/log-metric", content);

                if (!response.IsSuccessStatusCode)
                {
                    var errorContent = await response.Content.ReadAsStringAsync();
                    _logger.LogWarning("Failed to log metric {Key}: {Error}", key, errorContent);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error logging metric {Key} for run {RunId}", key, runId);
            }
        }

        private async Task LogParameterAsync(string runId, string key, string value)
        {
            try
            {
                // Truncate very long values
                if (value.Length > 500)
                {
                    value = value.Substring(0, 500) + "...[truncated]";
                }

                var paramData = new
                {
                    run_id = runId,
                    key = key,
                    value = value
                };

                var json = JsonConvert.SerializeObject(paramData);
                var content = new StringContent(json, Encoding.UTF8, "application/json");

                var response = await _httpClient.PostAsync("/api/2.0/mlflow/runs/log-parameter", content);

                if (!response.IsSuccessStatusCode)
                {
                    var errorContent = await response.Content.ReadAsStringAsync();
                    _logger.LogWarning("Failed to log parameter {Key}: {Error}", key, errorContent);
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error logging parameter {Key} for run {RunId}", key, runId);
            }
        }

        private async Task<string> GetOrCreateExperiment(string experimentName)
        {
            try
            {
                // Try to get existing experiment
                var getResponse = await _httpClient.GetAsync($"/api/2.0/mlflow/experiments/get-by-name?experiment_name={Uri.EscapeDataString(experimentName)}");

                if (getResponse.IsSuccessStatusCode)
                {
                    var content = await getResponse.Content.ReadAsStringAsync();
                    var experiment = JsonConvert.DeserializeObject<ExperimentResponse>(content);
                    return experiment.Experiment.ExperimentId;
                }

                // Create new experiment
                var createData = new
                {
                    name = experimentName
                };

                var createJson = JsonConvert.SerializeObject(createData);
                var createContent = new StringContent(createJson, Encoding.UTF8, "application/json");
                var createResponse = await _httpClient.PostAsync("/api/2.0/mlflow/experiments/create", createContent);

                if (createResponse.IsSuccessStatusCode)
                {
                    var createResponseContent = await createResponse.Content.ReadAsStringAsync();
                    var newExperiment = JsonConvert.DeserializeObject<ExperimentResponse>(createResponseContent);
                    return newExperiment.Experiment.ExperimentId;
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error in GetOrCreateExperiment");
            }

            return "0"; // Fallback to default experiment
        }
    }

    // Response classes for MLflow API
    public class RunResponse
    {
        public Run run { get; set; }  // lowercase to match JSON
    }

    public class Run
    {
        public RunInfo info { get; set; }  // lowercase to match JSON
        public RunData data { get; set; }
    }

    public class RunInfo
    {
        public string run_uuid { get; set; }  // This is the actual RunId!
        public string run_id { get; set; }    // Some versions use this
        public string experiment_id { get; set; }
        public string run_name { get; set; }
        public string user_id { get; set; }
        public string status { get; set; }
        public long start_time { get; set; }
        public string artifact_uri { get; set; }
        public string lifecycle_stage { get; set; }
    }

    public class RunData
    {
        public List<MLflowTag> tags { get; set; }
    }

    public class MLflowTag
    {
        public string key { get; set; }
        public string value { get; set; }
    }

    public class ExperimentResponse
    {
        public Experiment Experiment { get; set; }
    }

    public class Experiment
    {
        public string ExperimentId { get; set; }
        public string Name { get; set; }
        public string ArtifactLocation { get; set; }
        public string LifecycleStage { get; set; }
    }

    public class PredictionResult
    {
        public double Probability { get; set; }
        public string Label { get; set; }
        public DateTime Timestamp { get; set; }
    }
}