"""智能体各节点的结构化输出与 ReAct 工具参数定义。"""

from typing import List, Literal

from pydantic import BaseModel, Field

Category = Literal['旁白', '对话', '心理', '系统']


# ---------- Planner：角色表 ----------

class Character(BaseModel):
    name: str = Field(description="正文中的规范角色名，群体也可作为角色，如 众猴")
    aliases: List[str] = Field(default_factory=list, description="正文里出现过的别名、称呼、外号，如 美猴王；不含 我/他/我等 这类代词泛称")
    gender: Literal['男', '女', '群体', '未知'] = '未知'
    age: Literal['儿童', '少年', '青年', '中年', '老年', '未知'] = '未知'
    traits: str = Field(default='', description="不超过 20 字的身份/性格/嗓音特征")
    voice_style: str = Field(default='', description="不超过 12 字的说话语气，配音时作为语气指令，如 沉稳低缓、泼辣大嗓门；没有依据留空")


class CastPlan(BaseModel):
    characters: List[Character] = Field(description="所有会说话或有心理活动的角色")
    pov: Literal['第一人称', '第三人称'] = '第三人称'
    narrator_character: str = Field(default='', description="第一人称叙述时“我”对应的角色名，否则留空")
    notes: str = Field(default='', description="给后续标注员的注意事项，不超过 80 字")


# ---------- Executor：分批标注 ----------

class SegmentLabel(BaseModel):
    id: int
    category: Category
    speaker: str = Field(description="对话/心理填角色表中的规范名；旁白填 旁白；系统填 系统；无法判断填 未识别角色")
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(default='', description="不超过 20 字的依据")


class ChunkLabels(BaseModel):
    labels: List[SegmentLabel]


# ---------- Caster：角色 → 本地音色 ----------

class VoiceMapping(BaseModel):
    character: str
    voice_config: str = Field(description="必须是 available_voice_configs 中的名称；没有合适的留空")
    reason: str = ''


class VoiceCasting(BaseModel):
    mappings: List[VoiceMapping] = Field(description="每个角色一条")


# ---------- Librarian：角色 → 参考音频目录里的说话人 ----------

class LibraryPick(BaseModel):
    character: str
    voice_id: str = Field(description="必须是 voices 中的 id；没有合适的留空")
    reason: str = ''


class LibraryCasting(BaseModel):
    picks: List[LibraryPick] = Field(description="每个角色一条")


# ---------- Reviewer：ReAct 工具 ----------

class ReadSegments(BaseModel):
    """查看编号区间内片段的原文和当前标签，用于结合上下文判断说话人。"""
    start_id: int
    end_id: int


class SearchText(BaseModel):
    """在全文片段中搜索关键词，返回命中的片段编号和原文。"""
    keyword: str


class GetRoster(BaseModel):
    """查看当前角色表（规范名、别名、性别、特征）。"""


class LabelUpdate(BaseModel):
    id: int
    category: Category
    speaker: str
    reason: str = ''


class Relabel(BaseModel):
    """修正一个或多个片段的类别与说话人。speaker 必须是角色表中的规范名、旁白、系统或未识别角色。"""
    updates: List[LabelUpdate]


class ApplySuggestions(BaseModel):
    """采纳疑点清单里程序给出的修正建议（“建议=类别/说话人”）。只传核实过原文、确认无误的片段编号。"""
    ids: List[int]
    reason: str = ''


class AddCharacter(BaseModel):
    """向角色表添加漏掉的角色。校对结束后选角导演会补全其年龄、语气并重标相关批次。"""
    name: str
    aliases: List[str] = Field(default_factory=list)
    gender: Literal['男', '女', '群体', '未知'] = '未知'
    traits: str = ''


class MergeCharacter(BaseModel):
    """把重复/别名角色合并到规范名下，所有相关片段会一并改名。"""
    alias: str
    canonical: str


class Finish(BaseModel):
    """所有问题处理完毕（或确认无需修改）时调用，结束校对。"""
    summary: str


REVIEW_TOOLS = [ReadSegments, SearchText, GetRoster, Relabel, ApplySuggestions, AddCharacter, MergeCharacter, Finish]


# ---------- Replanner：按用户意见或校对结果修订角色表 ----------

class RosterRevision(BaseModel):
    characters: List[Character] = Field(description="修订后的完整角色表；没有改动的角色原样保留")
    relabels: List[LabelUpdate] = Field(default_factory=list, description="意见里点名的片段改动（有编号或能唯一定位的台词）")
    recheck: List[str] = Field(default_factory=list, description="台词归属需要重新判断的角色规范名：新增、拆分或身份变化的角色")
    notes: str = Field(default='', description="更新后给标注员的注意事项，不超过 120 字")
    reply: str = Field(default='', description="一句话告诉用户这次改了什么")


# ---------- Director：每个角色逐句定语气（CosyVoice3 指令控制） ----------

class ToneStyle(BaseModel):
    name: str = Field(description="2~4 字的语气名，如 平静、生气、哽咽、慌张、低声")
    instruct: str = Field(description="指令控制用的一句话，格式“请用……的语气说这句话。”，只写语气/情绪/音量/语速，不超过 30 字")


class LineTone(BaseModel):
    id: int
    tone: str = Field(description="tones 中的语气名")
    reason: str = Field(default='', description="不超过 12 字的依据，如 提示语“怒道”")


class ToneDirection(BaseModel):
    base: str = Field(description="这个角色最常用的语气名，必须出现在 tones 里")
    tones: List[ToneStyle] = Field(description="语气表：base 加上原文有依据、听感明显不同的其他语气")
    lines: List[LineTone] = Field(default_factory=list, description="只列语气不是 base 的台词；没列出的按 base 读")
