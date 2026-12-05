'''
Stage 5 setting: the loader already returns the whole graph plus class-balanced train/val/test indices,
so the setting passes everything to the method, runs it, saves the result, and evaluates on the test nodes.
'''

from local_code.base_class.setting import setting


class Setting_Graph(setting):

    def load_run_save_evaluate(self):
        data = self.dataset.load()

        self.method.data = data

        # run, save, evaluate, and return the scores
        learned_result = self.method.run()
        self.result.data = learned_result
        self.result.save()
        self.evaluate.data = learned_result

        return self.evaluate.evaluate()