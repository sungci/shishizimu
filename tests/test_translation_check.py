"""Synthetic bilingual pairs only. The checks should abstain when context is ambiguous."""
import unittest

from core.translation_check import conflicting_day, fact_warning


class TestTranslationCheck(unittest.TestCase):
    def check_pairs(self, expected, pairs):
        for zh, en in pairs:
            with self.subTest(zh=zh, en=en):
                self.assertEqual(fact_warning(zh, en, "英语"), expected)
                self.assertEqual(fact_warning(en, zh, "简体中文"), expected)

    def test_single_changed_value(self):
        self.check_pairs("数字", [
            ("会议有 25 人参加。", "There were 52 attendees."),
            ("总长是 1,200 米。", "The total is 120 metres."),
            ("比例为 3.5%。", "The rate is 5.3 percent."),
            ("总价为人民币 1,250 元。", "The total price is CNY 12,500."),
        ])

    def test_same_value_but_explicitly_different_units(self):
        self.check_pairs("单位", [
            ("距离为 15 公里。", "The distance is 15 meters."),
            ("重量为 2 吨。", "The weight is 2 kg."),
            ("重量为 10 千克。", "The weight is 10 grams."),
            ("预算是 500 美元。", "The budget is 500 yuan."),
        ])

    def test_formatting_and_conversions_are_not_contradictions(self):
        self.check_pairs("", [
            ("合计 1,000 件。", "We counted 1000 items."),
            ("重１，０００．００公斤。", "It weighs 1,000 kg."),
            ("共计 500 元。", "The total is RMB 500.00."),
            ("距离是 4 千米。", "The distance is 4 kilometres."),
            ("长度 1,000 米。", "The length is 1 km."),
            ("长 2.54 厘米。", "It is 1 inch long."),
            ("需要 1 加仑。", "We need 3.785 liters."),
            ("温度为 20°C。", "The temperature is 68°F."),
            ("数量为一万500。", "The quantity is 10,500."),
            ("共 300 万元。", "The total is 3 million yuan."),
            ("预算是 35,000 元。", "The budget is 5,000 dollars."),
            ("比例是 50%。", "The ratio is 0.5."),
            ("我们需要二十五人。", "We need 25 people."),
            ("发货 20 台。", "We shipped twenty units."),
            ("第一批 12 件，第二批 5 件。", "There were 5 items and 12 items."),
            ("确认 X12 型号。", "Confirm model X21."),
        ])

    def test_calendar_and_time_stay_out_of_quantity_check(self):
        self.check_pairs("", [
            ("今天下午 3 点见。", "See you at 15:00 today."),
            ("下午 3 点开会。", "We meet at 15."),
            ("路程约 1 小时。", "The journey takes 60 min."),
            ("2026 年交付。", "Delivery in 2027."),
            ("下月 2 号。", "On March 4."),
            ("明天开会。", "We will meet today."),
        ])
        self.assertEqual(conflicting_day("明天开会。", "We will meet today.", "英语"), ("明天", "tomorrow"))
        self.assertEqual(conflicting_day("Tomorrow afternoon", "今天下午", "中文"), ("Tomorrow", "明天"))
        self.assertIsNone(conflicting_day("今天和明天", "Today", "英语"))

    def test_opposing_polarity_requires_an_aligned_predicate(self):
        self.check_pairs("否定", [
            ("申请尚未批准。", "The application has been approved."),
            ("我们已经完成了工作。", "We have not yet completed the work."),
            ("我们不同意这项提议。", "We agree with this proposal."),
            ("我们需要调整计划。", "We don't need to adjust the plan."),
            ("我们不能继续。", "We can proceed."),
        ])

    def test_matching_negative_double_negatives_and_ambiguous_phrases(self):
        self.check_pairs("", [
            ("我们没有批准。", "We haven't approved it."),
            ("工作尚未完成。", "The work is not yet complete."),
            ("我们不得不接受。", "We have to accept."),
            ("他们不仅完成了工作。", "They finished the work as well."),
            ("我们需要更多信息。", "We need not only more information but also more time."),
            ("没有问题。", "Everything is fine."),
            ("我们没有反对。", "We agreed."),
            ("工作尚未完成。", "Work is still in progress."),
            ("工作尚未完成。", "They have yet to complete the work."),
            ("申请尚未批准。", "It is waiting to be approved."),
            ("申请待批准。", "The application has not been approved."),
            ("未来计划非常重要。", "The future plan is important."),
            ("我们是否需要调整？", "Do we need to make changes?"),
            ("我们同意，但没有批准。", "We agreed, but did not approve it."),
        ])

    def test_unsupported_or_missing_input(self):
        self.assertEqual(fact_warning("需要 20 件。", "We need 30 items.", "日语"), "")
        self.assertEqual(fact_warning("", "Not approved.", "中文"), "")
        self.assertEqual(fact_warning("数量 20", "", "English"), "")
