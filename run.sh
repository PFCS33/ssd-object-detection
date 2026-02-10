#!/bin/bash

# SSD Object Detection - Run Script
# Usage: 
#   ./run.sh train                              # Train the model
#   ./run.sh test <model_id> [data] [th] [save] # Test with specific model ID and optional parameters
#   ./run.sh eval <model_id>                    # Evaluate model and generate PR curves

# check if at least one argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: $0 {train|test|eval}"
    echo ""
    echo "Commands:"
    echo "  train                              - Train the SSD model"
    echo "  test <model_id> [data] [th] [save] - Test with model ID and optional parameters"
    echo "  eval <model_id>                    - Evaluate model and regenerate PR plots"
    echo ""
    echo "Test Parameters:"
    echo "  model_id : Required model timestamp ID"
    echo "  data     : Optional custom data path (default: data/test/images/)"
    echo "  th       : Optional confidence threshold (default: 0.5)"
    echo "  save     : Optional save directory name (default: predict)"
    echo ""
    echo "Examples:"
    echo "  $0 train"
    echo "  $0 test 20251117_020302"
    echo "  $0 test 20251117_020302 data/custom/images/"
    echo "  $0 test 20251117_020302 data/custom/images/ 0.7"
    echo "  $0 test 20251117_020302 data/custom/images/ 0.7 results"
    echo "  $0 eval 20251117_020302"
    exit 1
fi

case "$1" in
    "train")
        echo "Starting SSD training..."
        python main.py train
        ;;
    "test")
        if [ -z "$2" ]; then
            echo "Error: Model ID is required for testing"
            echo "Usage: $0 test <model_id> [data] [th] [save]"
            echo "Example: $0 test 20251117_020302"
            echo "Example: $0 test 20251117_020302 data/custom/images/ 0.7 results"
            exit 1
        fi
        
        MODEL_ID="$2"
        DATA_PATH="$3"
        THRESHOLD="$4"
        SAVE_DIR="$5"
        
        echo "Testing SSD model with ID: $MODEL_ID"
        
        # Build command with optional parameters
        CMD="python main.py test --id $MODEL_ID"
        
        if [ -n "$DATA_PATH" ]; then
            echo "Using custom data path: $DATA_PATH"
            CMD="$CMD --data $DATA_PATH"
        fi
        
        if [ -n "$THRESHOLD" ]; then
            echo "Using confidence threshold: $THRESHOLD"
            CMD="$CMD --th $THRESHOLD"
        fi
        
        if [ -n "$SAVE_DIR" ]; then
            echo "Saving results to: $SAVE_DIR"
            CMD="$CMD --save $SAVE_DIR"
        fi
        
        echo "Executing: $CMD"
        eval $CMD
        ;;
    "eval")
        if [ -z "$2" ]; then
            echo "Error: Model ID is required for evaluation"
            echo "Usage: $0 eval <model_id>"
            echo "Example: $0 eval 20251117_020302"
            exit 1
        fi
        echo "Evaluating SSD model with ID: $2"
        python main.py eval --id "$2"
        ;;
    *)
        echo "Invalid command: $1"
        echo "Valid commands: train, test, eval"
        exit 1
        ;;
esac