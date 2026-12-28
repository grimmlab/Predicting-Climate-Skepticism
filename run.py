import pipeline_predictions
import pipeline_XAI
import argparse

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('-DV','--DEPENDENT_VARIABLES', nargs='+', required=True)
    parser.add_argument('-E', '--EXPERIMENTS', nargs='+', required=True)
    parser.add_argument('-s', '--seeds', type=int, required=True)

    args = vars(parser.parse_args())

    best_model_name = pipeline_predictions.run(**args)
    pipeline_XAI.run(DEPENDENT_VARIABLES=args['DEPENDENT_VARIABLES'], EXPERIMENTS=args['EXPERIMENTS'], seeds=args['seeds'], best_model_name=best_model_name)

    # --seeds
    # 1
    # --DEPENDENT_VARIABLES
    # Trend
    # Attribution
    # Impact
    # --EXPERIMENTS
    # DEMOGRAPHICS
    # DISPOSITIONS
    # CONVICTIONS
    # CLIMATE_OPINION
    # CLIMATE_POLICY
    # CLIMATE_SUPPORT
    # CLIMATE_ACTIONS
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS
    # CLIMATE_OPINION#CLIMATE_POLICY#CLIMATE_SUPPORT#CLIMATE_ACTIONS
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#CLIMATE_OPINION#CLIMATE_POLICY#CLIMATE_SUPPORT#CLIMATE_ACTIONS
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#east_germany
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#west_germany
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#young_age
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#old_age
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#low_income
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#high_income
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#male
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#female
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#non_academics
    # DEMOGRAPHICS#DISPOSITIONS#CONVICTIONS#academics
