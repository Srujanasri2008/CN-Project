#include "qlearning-helper.h"
#include "ns3/qlearning-routing.h"

namespace ns3 {
namespace sgmarl {

QlearningHelper*
QlearningHelper::Copy() const
{
    return new QlearningHelper(*this);
}

Ptr<Ipv4RoutingProtocol>
QlearningHelper::Create(Ptr<Node> node) const
{
    Ptr<QlearningRouting> proto = CreateObject<QlearningRouting>();
    node->AggregateObject(proto);
    return proto;
}

} // namespace sgmarl
} // namespace ns3
