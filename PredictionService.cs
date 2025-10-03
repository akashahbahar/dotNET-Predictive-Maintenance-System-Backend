using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.IO;
using System.Threading.Tasks;
using PredictiveMaintenanceAPI.Services;

namespace PredictiveMaintenanceSystem
{
    public class PredictionService
    {
        private readonly MLContext _mlContext;
        private readonly ITransformer _model;
        private readonly PredictionEngine<ModelInput, ModelOutput> _engine;
        private readonly MLflowService _mlflowService;

        public PredictionService(MLflowService mlflowService)
        {
            _mlContext = new MLContext();
            _model = _mlContext.Model.Load("model.zip", out _);
            _engine = _mlContext.Model.CreatePredictionEngine<ModelInput, ModelOutput>(_model);
            _mlflowService = mlflowService;
        }

        public async Task<ModelOutput> PredictAsync(ModelInput input)
        {
            // Create MLflow run for tracking
            var runId = await _mlflowService.CreateRunAsync();

            // Make prediction using the loaded model
            var prediction = _engine.Predict(input);

            // Log prediction to MLflow
            await _mlflowService.LogPredictionAsync(runId, input, new PredictionResult
            {
                Probability = prediction.Probability,
                Label = prediction.WillFailWithin2h ? "WillFail" : "Normal",
                Timestamp = DateTime.UtcNow
            });

            return prediction;
        }
    }

    /*public class ModelInput
    {
        public float MachineID { get; set; }
        public string Timestamp { get; set; }
        public float Temperature_last { get; set; }
        public float Vibration_last { get; set; }
        public float Pressure_last { get; set; }
        public float RunTimeHours_last { get; set; }
        public float Temperature_mean { get; set; }
        public float Temperature_std { get; set; }
        public float Vibration_mean { get; set; }
        public float Vibration_std { get; set; }
        public float Vibration_rms { get; set; }
        public float Vibration_spec_energy { get; set; }
        public float Pressure_mean { get; set; }
        public float Pressure_std { get; set; }
    }*/

    /*public class ModelOutput
    {
        public bool PredictedLabel { get; set; }
        public float Score { get; set; }
        public float Probability { get; set; }
        public bool WillFailWithin2h => PredictedLabel;
    }*/
}