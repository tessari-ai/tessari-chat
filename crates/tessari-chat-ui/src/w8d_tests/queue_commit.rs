//! Queue cleanup on commit tests (`opencode_chat_adoption` filter).

use tessari_chat_types::ChatId;

use crate::send_queue::SendQueue;

#[test]
fn opencode_chat_adoption_queue_commit_removes_staged_items_with_loss_accounting() {
    let mut q = SendQueue::new();
    let a = ChatId::new();
    let b = ChatId::new();
    q.enqueue(a, "queued after u2 one".to_string(), Vec::new(), None);
    q.enqueue(a, "queued after u2 two".to_string(), Vec::new(), None);
    q.enqueue(a, "keep tail".to_string(), Vec::new(), None);
    q.enqueue(b, "other chat item".to_string(), Vec::new(), None);

    let ids: Vec<u64> = q.items(a).iter().take(2).map(|it| it.id).collect();
    assert_eq!(ids.len(), 2);
    let removed = q.remove_items_by_id(a, &ids);
    assert_eq!(
        removed, 2,
        "commit removes recorded staged queue items without dispatching"
    );
    assert_eq!(q.len(a), 1, "unrecorded item for chat remains");
    assert_eq!(q.len(b), 1, "other chat queue untouched");
    assert!(
        q.loss_accounting_holds(),
        "removed items counted in deleted_total, loss holds"
    );
}
